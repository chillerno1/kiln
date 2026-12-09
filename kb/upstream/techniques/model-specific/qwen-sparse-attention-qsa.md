---
id: qwen-sparse-attention-qsa
name: "Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells"
category: model-specific
secondary_categories:
  - attention-kernels
  - kv-cache
summary: "Implement the sparse attention layers of Qwen4 and Qwen3.8-Flash-Next: a small 4-head MQA
  indexer scores mean-pooled groups of 4 keys, an exact radix select keeps the top 512 groups (2,048
  cells) plus the unfinished group, and the GQA attention runs split-KV over only those cells, so
  long-context attention cost stops growing with context."
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120, local verification for qfnx)
hardware_features:
  - mma.sync m16n8k16 FP16 tensor cores
  - ldmatrix.x4
  - cp.async
  - split-KV reduction
  - CUDA graphs with device-side position pointer
model_features:
  - Qwen Sparse Attention indexer (budget 2048, compress ratio 4, 4 query heads x 128 + 1 raw key x
    128)
  - GQA with head_dim 256
  - partial RoPE on 64 dims
  - sigmoid output gate per head
  - (1 + w) q/k norms
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: memory bandwidth
related:
  - split-kv-flash-decoding
  - split-kv-multi-query-verify-attention
  - split-kv-split-count-policy
  - sparse-attention-tensor-core-prefill
  - nvfp4-qat-matched-kv-cache
  - int8-per-token-head-kv-cache
  - graph-capturable-device-side-params
  - latent-sparse-attention-clustered-buckets
  - native-vision-tower-mrope
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: QSA 0.95 ms/token at M=1 decode and 2.96 ms at M=8 verify, 2x RTX 3090 (from the q4x build
      report)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: Selection identical to cpu_ref; attention vs cpu_ref on the dequantized cache 4.4e-4; local
      8K prefill QSA attention 85 -> 44 ms; hc+qsa 1.74 ms of a 14.23 ms T=1 decode step on the test
      machine
lineage:
  origin: QSA is Qwen's architecture (HF Qwen4ExpTextAttention / Qwen4ExpTextQSAIndexer). q4x's kernel
    header says it was verified against llama.cpp's qwen4exp.cpp and exllamav3's
    modules/qsa_indexer.py; q4x's BLUEPRINT lists Strata / Xolotl's native_qsa_indexer.cu as studied
    reference CUDA. qfnx ported q4x's qsa.cuh to Qwen3.8-Flash-Next's geometry.
  credit:
    - Qwen (QSA design)
    - llama.cpp contributors (qwen4exp.cpp in PR 33626)
    - turboderp (exllamav3)
    - Niko1221 / @coldniko (Strata)
    - Indras-Mirror (Xolotl)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/Niko1221/Strata
    - https://github.com/ggml-org/llama.cpp/pull/33626
---

## What it does

Qwen4-35B-A3B and Qwen3.8-Flash-Next interleave Gated DeltaNet layers with full-attention layers that use Qwen Sparse
Attention (QSA): every 4th layer (in Qwen3.8-Flash-Next, layers 3, 7, ..., 47 plus the MTP layer). Each QSA layer has
a small indexer that picks at most 2,048 KV cells per query token, and the main attention reads only those cells. An
engine has to implement the indexer exactly like the reference (selection differences change outputs), keep the extra
indexer caches, and run the sparse attention fast at decode (M=1), speculative verify (M up to 8-16) and prefill.

## How it works

**Geometry.**

| | Qwen4-35B-A3B (q4x) | Qwen3.8-Flash-Next (qfnx) |
|---|---|---|
| Query / KV heads | 16 / 2 (GQA 8) | 24 / 2 (GQA 12) |
| Head dim | 256 | 256 |
| RoPE | partial, first 64 dims, split-half pairs, theta 1e7 | same 64 dims, interleaved 3D M-RoPE, sections [11, 11, 10] |
| q_proj output | per head 256-d query then 256-d output gate | same, `[T, 24, 2, 256]` |
| Output | head output x sigmoid(gate) before o_proj | same, o_proj [2560, 6144] |
| Indexer | 4 query heads x 128 + 1 raw key x 128 | same |

`q_norm` / `k_norm` and the indexer's `q_layernorm` / `k_layernorm` are RMSNorms applied as `(1 + w)`.

**Indexer.**

1. `index_qk_proj` gives `[T, 640]`: 4 query heads of 128, then one raw key of 128.
2. Raw keys are cached in FP16. Each time a group of 4 consecutive raw keys completes, it is mean-pooled in FP32,
   RMS-normed with `k_layernorm`, RoPE'd at the position of the group's *first* token, and stored in `pooled_k[g]`.
3. Score of query token t against group g: `sum over h<4 of ReLU(q_h . pooled_k[g]) / sqrt(128)`, for groups
   `g < n_complete(pos) = (pos + 1) / 4`. For T >= 4, q4x uses a tensor-core path `qsa_indexer_score_tc`: a CTA tiles
   16 queries x 64 pooled groups with `mma.sync.m16n8k16` and `ldmatrix.x4`, loading each pooled-key tile once for
   all 16 queries x 4 heads.
4. If `n_complete <= 512`, every visible cell is selected (dense causal attention, `n_sel = -1`). Otherwise the
   top 512 groups are selected and expanded to their 2,048 cells in ascending order, followed by the 0-3 cells of the
   unfinished group, which are always attended (up to 2,051 or 2,052 slots).

**Exact, deterministic top-512.** `qsa_indexer_select` (one 256-thread block per token) does a 4-pass 8-bit MSB radix
select for the 512th-largest score. Because ReLU sums are never negative, the IEEE-754 bits of the scores order the
same way as unsigned integers, so the select runs on raw bits with a 256-bin shared-memory histogram per pass. Ties
go to the lower group index, which makes the selection deterministic. The selection output equals the CPU reference.

**Attention.** `qsa_attn_splitkv` (grid `(n_splits, 2 KV heads, T)`, 128 threads) handles one KV head for one split
and one token: all GQA query heads that share the KV head use each dequantized K/V tile once. It dequantizes 16 keys
(FP16, INT8 or NVFP4) into 16 KB of shared memory, computes `K[16,256] x Q[8,256]^T` and `P x V` with
`mma.sync.m16n8k16`, and keeps an online softmax with one rescale per 16 keys. Splits partition the selected key list
evenly. `qsa_attn_reduce_gate` merges the splits and applies `sigmoid(gate)`. qfnx uses 32 splits for t < 8 so the
3090's 82 SMs stay busy. Prefill has dense and sparse MMA kernels (`qsa_attn_prefill_mma`,
`qsa_attn_sparse_prefill_mma`; qfnx adds v2-v4 variants per KV format).

**Graph replay.** Positions come from a device pointer (`pos_ptr`, in qfnx `{pos0, rope_delta}`) so the same captured
CUDA graph works at every position, including Qwen-VL position shifts after images.

**KV caches per QSA layer (qfnx, NVFP4 mode).** K and V `[max_ctx, 2, 128]` bytes of E2M1 pairs with f16 scales per 16
elements, raw indexer keys `[raw_cap, 128]` f16 in a ring (`raw_cap >= T + 3`), pooled keys `[max_ctx/4, 128]` f16, and
each group's 3D RoPE position. That is 707 B per token per layer with the ring (963 B keeping all raw keys), 2.07 GiB
for 12 layers at 256K context (2.24 GiB with the MTP layer). q4x keeps FP16 (`kv_mode 0`) and INT8 per-(position,
head) (`kv_mode 1`, 1.008 B/element, 11.5 GB at 1M context) as exact and reference paths.

## Why it fits the hardware and the model

Past 2,048 tokens of context the main attention reads a fixed 2,048-2,051 cells per head group, so decode attention
cost is flat in context length. The remaining context-dependent work is the indexer: one 128-wide dot per pooled
group per query head, a quarter of the positions, on keys that are much smaller than the 2 x 256-wide main KV. The
split-KV layout matters on a 3090 because a single token with 2 KV heads would otherwise occupy only 2 CTAs. GQA 8 or
12 maps well to an `m16n8k16` tile with the query heads as the N dimension.

## Results

| Project | Measurement | Conditions |
|---|---|---|
| q4x | QSA 0.95 ms per token at M=1; 2.96 ms at M=8 verify | 2x RTX 3090, Qwen4-35B-A3B, from the build's final report |
| qfnx | selection identical to `cpu_ref`; attention error 4.4e-4 vs `cpu_ref` on the dequantized cache | RTX 5090 local tests |
| qfnx | QSA sublayer error <= 1.4e-3 (FP16 KV) vs a CPU F32 reference forward at real widths | RTX 5090, 4-layer check |
| qfnx | 8K prefill QSA attention 85 -> 44 ms | local, after the prefill kernel rework |
| qfnx | hc+qsa 1.74 ms of 14.23 ms decode T=1; 2.69 ms of 27.31 ms verify T=5 | the test machine (2x 3090), first real step profile |
| qfnx | NVFP4 KV on random data 15% relative error vs unquantized f32 layer output (FP16 KV 4.5e-4) | flagged to re-measure on real activations before making NVFP4 default |

## Tradeoffs and pitfalls

- HF's reference uses `torch.topk`, whose tie order is unspecified. An engine that wants run-to-run determinism has
  to pick a rule (q4x and qfnx: lower group index wins) and accept that it may differ from HF on exact ties.
  qfnx's spec notes that Strata's per-cell top-k is comparable but not necessarily identical on ties.
- HF rotates each pooled key at the position of the group's first token, not its last or middle. Getting this wrong
  passes shape checks and silently changes selection.
- Only complete groups are eligible for selection; the unfinished group's 0-3 cells are attended outside the budget.
  Forgetting them drops the most recent tokens from attention.
- The raw-key ring (`raw_cap >= T + 3`) saves memory but forces QSA prefill sub-chunks to run in causal pieces, since
  a group can only be pooled once its 4 raw keys are present.
- The indexer's own caches add to KV size: qfnx found its design doc's 1.7 GiB at 256K too low; the real figure was
  2.07 GiB for 12 layers.
- Below 513 complete groups (about 2K tokens) the layer is plain dense causal attention, so short-context tests do
  not exercise the sparse path. Test above 2,052 tokens.
- For padded or packed batches, map cumulative valid-token ranks back to physical cache slots (QFN_SPEC.md).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [model: qwen4](<https://github.com/ggml-org/llama.cpp/pull/33626>)

## Related techniques

- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<../attention-kernels/split-kv-multi-query-verify-attention.md>)
- [Split count and rows-per-block sizing for split-KV attention](<../attention-kernels/split-kv-split-count-policy.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<../attention-kernels/sparse-attention-tensor-core-prefill.md>)
- [NVFP4 (E2M1 block-16 + scale) KV cache matched to the model's KV QAT](<../kv-cache/nvfp4-qat-matched-kv-cache.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [Latent Sparse Attention with clustered buckets in a learned index space](<../attention-kernels/latent-sparse-attention-clustered-buckets.md>)
- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<./native-vision-tower-mrope.md>)

<!-- END GENERATED REFERENCES -->
