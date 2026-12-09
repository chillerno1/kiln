---
id: split-kv-flash-decoding
name: Split-KV (flash-decoding) decode attention
category: attention-kernels
secondary_categories:
  - launch-fusion
summary: Split one sequence's keys across many blocks, each computing a partial softmax-weighted sum
  with its running max and sum, then merge the partials with a log-sum-exp rescale, so single-token
  decode attention fills the GPU instead of running on a handful of SMs.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - AMD Instinct MI325X (gfx942)
hardware_features:
  - SM-count-aware grid sizing
  - shared-memory KV row staging
  - CUDA graphs (fixed launch shape)
model_features:
  - "DeepSeek-V4.1 MQA sparse attention: 128-token window + top-512 compressed rows (FP8 window, FP4
    compressed KV), attention sink"
  - Qwen3.5 / Qwen3.8 long context on the 1-in-4 full-attention layers
  - DFlash2 drafter block attention
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen4-35B-A3B
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - split-kv-split-count-policy
  - split-partial-layout
  - split-kv-multi-query-verify-attention
  - stream-k-flat-key-partition
  - one-round-parallel-split-merge
  - last-arriver-split-merge-ticket
  - fixed-reference-max-atomic-split-merge
  - cluster-dsmem-split-merge
  - fused-split-merge-epilogue
  - cuda-graph-per-decode-step-shape
  - gqa-packed-decode-attention
  - volta-mqa-sparse-attention-hmma
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: "RTX 3090 (the test machine): decode attention 276 -> 21 us per layer; decode 49 -> 32
      ms/token (20.3 -> 31.5 tok/s), 3,000-token prompt"
  - project: dsx
    status: default
    date: 2026-10-23
    result: "MI325X batched decode at small B: split attention 6.4 -> 1.4 ms per step"
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "Qwen3.5-9B, RTX 5090: decode after a 64K prompt 17 -> 76 tok/s (fixed 2,048-key ranges),
      then 85 tok/s at 8K and 78 at 64K with GPU-sized ranges"
  - project: q4x
    status: default
    date: 2026-12-04
    result: df2_block_attn 242 -> 67 us/layer together with the tensor-core rewrite; results
      bit-identical (0 ULP)
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: merge-free (no split) designs priced out at batch 1 on H200; a whole-window SIMT build
      scored 0.174-0.245 of baseline speed
  - project: muse-kernel
    status: default
    date: 2026-11-04
    result: "split-KV retained: head-owned no-merge variant 7.2 -> 35.2 us; request-local full-verify
      slices full16 .996791/full32 .955109"
lineage:
  origin: Flash-Decoding (Tri Dao, Daniel Haziza, Francisco Massa, Grigory Sizov, October 2023), the
    split-KV decode path of FlashAttention, also used by FlashInfer. The GPU-sized split rule in
    pocket-engine and the MQA sparse-row tiling in dsx are original to those projects.
  credit:
    - Tri Dao
    - Daniel Haziza
    - Francisco Massa
    - Grigory Sizov
    - project contributors (dsx, pocket-engine sessions)
    - Strata (dflash2.cu empty-chunk skip)
    - Muse team Research agent (chain model)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2311.01282
    - https://crfm.stanford.edu/2023/10/12/flashdecoding.html
    - https://github.com/Niko1221/Strata
    - https://pytorch.org/blog/flash-decoding/
---

## What it does

At decode, each sequence has one new query token per step. A plain attention kernel launches one block per
(sequence, head) or per (sequence, KV head) and walks all keys inside it. With a few sequences that is a few dozen
blocks on a GPU with 80 to 170 SMs, and each block runs a long serial loop. Split-KV attention (Flash-Decoding)
cuts the key range of one sequence into chunks, gives each chunk its own block, and has each block produce a
*partial*: the unnormalized output `O_s = sum_j exp(s_j - m_s) v_j`, the chunk's max `m_s` and its sum
`l_s = sum_j exp(s_j - m_s)`. A merge pass then combines them:

```
m = max_s m_s
l = sum_s l_s * exp(m_s - m)
O = sum_s O_s * exp(m_s - m) / l
```

This is exact, not an approximation: the result matches unsplit softmax attention up to float rounding.

## How it works

**dsx, DeepSeek-V4.1 sparse attention (RTX 3090).** Each layer attends to ~640 rows per query: a 128-token FP8
window plus the 512 compressed rows the indexer picked (FP4-coded). All 64 heads share those rows (MQA). The old
`sparse_attn` ran one warp per head over all 640 rows in series, with a warp reduction and an `exp` per row and only
8 blocks. It measured 276 us per layer (0.39 ms inside the engine). `sparse_attn_tile` stages 32 rows in shared
memory and serves 16 heads per block, on grid `(T, H/16, rows/32)`. Each block decodes its rows once (FP8 window,
FP4 compressed) and computes q·k for 16 heads, a local max and sum, and a partial output. `sparse_attn_merge`
adds the tiles and the attention sink. The kernel serves decode and verify / short prefill passes with T <= 8
tokens. A later fusion (`sparse_attn_merge_rf`) folds inverse RoPE and the fake-FP8 rounding into the merge.

**pocket-engine, Qwen3.5 / Qwen3.8 full-attention layers.** The first version (b923ce2) split each sequence's keys
into fixed 2,048-key ranges. `attn_merge`, one 256-thread block per (token, query head), combines the ranges in
order and applies the output gate and the optional FP8 copy. The grid covers the maximum number of ranges and
blocks past a sequence's length return at once, so the launch shape is constant and CUDA graphs can capture it.
Fixed 2,048-key ranges gave an 8K sequence only 16 blocks, so [revision omitted] sizes the split to the GPU instead:

```rust
// ranges per decode token for a step of t tokens: ~4 blocks per SM
fn split_ranges(t: usize, hkv: usize, sms: usize) -> usize {
    (4 * sms).div_ceil(t * hkv).clamp(1, SPLIT_MAX)   // SPLIT_MAX = 64
}
```

Each sequence then uses as many of those ranges as its length fills at no fewer than 256 keys per range
(`SPLIT_MIN_KEYS`), and a warp loads four keys at once. The partial buffer holds `HEAD_DIM + 2` floats per (row,
range): O plus max and sum. On AMD (1165f2a) the minimum range is 64 keys (`POCKET_SPLIT_MIN_KEYS`), because the
gfx942 decode kernel keeps few loads in flight per wave and needs more waves.

**q4x, DFlash2 drafter block attention.** Splits are sized for the full 2,048-token drafter KV ring, so at short
context many splits have no keys. `df2_block_attn` now returns early when `k_begin >= nkeys`, and the merge sees
the same result bit for bit (0 ULP).

**dsx-amd batched decode.** At small batch on the MI325X the same split brought batched attention from 6.4 to
1.4 ms per step. Commit [revision omitted] shipped it together with other small-batch fixes: outputs cleared by the
preceding prep kernel instead of 162 separate `vzero` launches, an expert job table sized by picks with a block
scan, and packed scale math that made the expert kernels 8-11% faster. With all of them, 12 sessions with distinct
4K contexts went from 29.4 to 26.9 ms per step (37 tok/s per session), and Lucebox KL stayed unchanged (B=8
0.0835-0.0852, B=32 0.082-0.084, against 0.081-0.085 for plain decode).

## Why it fits the hardware and the model

A decode step reads the whole KV cache once and does little math on it, so the time floor is cache bytes over
bandwidth. That floor is only reachable when enough blocks are in flight to cover memory latency on every SM. One
long sequence or a few sequences cannot provide that without splitting. MQA and GQA make splitting cheaper still:
a block that loads a chunk of K/V once can score all heads sharing it (16 in dsx's tile, all query heads of a KV
head in pocket-engine).

The split is not free. Each split pays a prologue (load q, set up addresses), writes a partial, and the merge reads
all partials back. With short contexts, or when the batch alone already fills the GPU, splitting adds cost. That
is why the split count is computed from batch, heads and SM count (see [split-kv-split-count-policy](<./split-kv-split-count-policy.md>)), and why
pocket-engine returns 1 (no split) when `t * hkv` already gives four blocks per SM.

The Muse team's analysis for the Open Kernel Challenge (H200, batch 1) priced the opposite design, no split, and
rejected it. One CTA per KV head walking 33 stages of ~1.5K cycles costs ~50K cycles (~25 us), against ~8.5K
cycles for a lean split design. The alternatives they considered also lost on paper. A last-arriver merge, where
one CTA reads ~811 KB of partials, costs ~6-10 us. A tree merge across 32 CTAs takes log2(32) = 5 rounds of ~2,000
cycles, worse than one all-wait plus one wide load. At batch 1 the split is needed for latency, not for bandwidth.

## Results

| Project | Hardware | Condition | Before | After |
|---|---|---|---|---|
| dsx | RTX 3090 (the test machine) | decode attention per layer, ~640 sparse rows | 276 us | 21 us |
| dsx | RTX 3090 (the test machine) | decode, 3,000-token prompt, 1017 quant | 49 ms/token (20.3 tok/s) | 32 ms/token (31.5 tok/s) |
| dsx | RTX 3090 (the test machine) | 6-token verify pass | 173 ms | 157 ms |
| dsx-amd | MI325X | batched decode attention per step, small B | 6.4 ms | 1.4 ms |
| pocket-engine | RTX 5090, Qwen3.5-9B | decode after 64K / 32K / 8K prompt, fixed 2,048-key ranges | 17 / 28 / 57 tok/s | 76 / 76 / 78 tok/s |
| pocket-engine | RTX 5090, Qwen3.5-9B | GPU-sized ranges, 8K / 64K context | 78 / 76 tok/s | 85 / 78 tok/s (near cache-read bandwidth) |
| pocket-engine | MI325X, Qwen3.8-27B | 64-key ranges at 32 and 64 sequences in flight | baseline | +2-3% |
| q4x | RTX 3090 | df2_block_attn per layer (with tensor-core rewrite) | 242 us | 67 us |
| muse-kernel | H200 | whole-window FP32 SIMT query-head CTAs, no merge (attempt004452; online 512 / online 1024 / two-pass 1024, d1s) | incumbent 1.0 | 0.174 / 0.207 / 0.245 (speed ratio; scalar work, repeated KV reads and only 16 head CTAs outweighed the saved merge) |

Quality: dsx matched the f64 reference to one bf16 step (tests/gpu_attn) and the decode-path eval was unchanged (KL
0.461 vs 0.458, top-1 73.0% vs 72.5% on 2 x 1,024 Lucebox eval tokens). pocket-engine kept 286 of 288 greedy picks
over 3,300-token prompts on 9B.

**Muse decode layer confirmation (Nov 3-4, 2026).** Direct head-owned decode-1 sliding attention (16 CTAs, whole 2048-token window, no split merge) ran 35.2 us against 7.2 us with split-KV (.2035). Giving each full-verify request its own proportional CTA slice, to avoid cross-request pipeline restarts, lost .997 at full16 and .955 at full32.

## Tradeoffs and pitfalls

- **Fixed-size ranges under-split moderate contexts.** pocket-engine's first 2,048-key ranges gave an 8K sequence 16
  blocks on a 170-SM GPU. Size by the GPU, not by a constant.
- **Keep the launch shape fixed for graphs.** Launch the maximum range count and let surplus blocks exit, or capture
  one graph per split count. qfnx found that varying the split count with the token count breaks the agreement
  between speculative and plain decoding (see [split-kv-split-count-policy](<./split-kv-split-count-policy.md>)).
- **Skip empty splits.** When splits are sized for the maximum context, short contexts launch blocks that do
  nothing useful (q4x df2_block_attn).
- **Check logits old against new.** dsx kept the old kernel behind `DS41_OLD_ATTN=1` and compared logits on the eval
  text before switching the default.
- **Merge cost grows with split count.** Each extra split adds a partial (O plus two floats) that the merge must
  read; see [split-partial-layout](<./split-partial-layout.md>) and the merge pages for how the Muse kernels kept it to one round.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashDecoding++: Faster Large Language Model Inference on GPUs](<https://arxiv.org/abs/2311.01282>)
- [Stanford CRFM](<https://crfm.stanford.edu/2023/10/12/flashdecoding.html>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [Flash-Decoding for long-context inference - PyTorch](<https://pytorch.org/blog/flash-decoding/>)

## Related techniques

- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<./split-kv-multi-query-verify-attention.md>)
- [Stream-K / LeanAttention flat equal-work key partition across the batch](<./stream-k-flat-key-partition.md>)
- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<./fixed-reference-max-atomic-split-merge.md>)
- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine](<./fused-split-merge-epilogue.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [MQA sparse attention as a GEMM on Volta m8n8k4 tensor cores (vattn_mma, then vattn2)](<./volta-mqa-sparse-attention-hmma.md>)

<!-- END GENERATED REFERENCES -->
