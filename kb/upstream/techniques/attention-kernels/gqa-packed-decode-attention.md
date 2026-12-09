---
id: gqa-packed-decode-attention
name: GQA row packing in decode/verify attention so each KV row is read once
category: attention-kernels
secondary_categories:
  - kv-cache
  - speculative
summary: Stack every query row that shares a KV head (the G query heads of the group, times the 1-8
  tokens of a decode or verify step) into the M dimension of one tensor-core tile or one block, so
  the KV cache row is loaded and decoded once per KV head instead of once per query head.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120)
hardware_features:
  - wgmma m64 FP8/FP16 tiles
  - mma.sync m16n8k16 tiles
  - WMMA BF16 m16n16k16
  - shared-memory KV staging
model_features:
  - GQA 8 query heads per KV head (Muse Spark, TP8)
  - GQA 7:1 (Nanbeige4.3)
  - GQA 4 or 6 (Qwen3.5/3.8)
  - speculative verify blocks of 4-8 tokens
models:
  - Muse Spark challenge model
  - Nanbeige4.3-33B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - kv-head-pair-full-cache-line
  - split-kv-flash-decoding
  - split-kv-multi-query-verify-attention
  - int8-gqa-decode-attention
  - attention-cta-decomposition-variants
  - xqa-stage-split-attention
  - gqa-shared-flash-prefill-mma-sync
  - batch1-sliding-verify-one-tile-per-cta
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: baseline design of every kept Muse attention kernel; FA3's 192-row tile wastes 96% / 67% of
      softmax rows at q_len 1 / 8; all head-split alternatives lost (0.11-0.97x)
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: RTX 5090, Nanbeige4.3-33B, 16K retrieval decode ~24 -> 30 tok/s, answer correct, no
      short-PPL regression
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "with split-KV (the tested revision): Qwen3.5-9B on RTX 5090 decodes at 76 tok/s after 64k
      and 32k prompts (was 17 and 28) and 78 after 8k (was 57), near KV-read bandwidth; verify-row
      sharing (planned) estimated to save ~1.1 ms per 32k sequence per step"
lineage:
  origin: Standard GQA KV-sharing idea. FlashAttention-3's PackGQA packs query heads into the M tile,
    TensorRT-LLM's XQA kernel packs heads and spec-dec tokens (Q_HEADS_PER_CTA 64), FlashInfer packs
    rows as (token, head). HyperQwen's verify attention shares K/V across verify tokens. Each
    project's implementation is its own.
  credit:
    - Tri Dao et al. (FlashAttention-3)
    - NVIDIA TensorRT-LLM XQA
    - FlashInfer team
    - syv-ai (HyperQwen)
    - colinlikescode
    - vjeux (OKC base kernel)
  confidence: high
  source_urls:
    - https://github.com/Dao-AILab/flash-attention/tree/main/hopper
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/vjeux/okc-2026
    - https://modal.com/blog/flash-attention-4-faster
---

## What it does

At decode, attention is bandwidth-bound on the KV cache. In a GQA model, G query heads share each KV head, and a
speculative verify step adds T query tokens that all attend to the same history. A naive kernel that gives each
query head (or each token) its own warp or CTA reads, and for a compressed cache decodes, every KV row G x T times.
Row packing makes the rows that share a KV head into one problem: rows = G heads x T tokens go into the M
dimension of one MMA tile (or into one block's warps), the KV tile is staged once, and QK and PV run for all rows
at once.

## How it works

The common pattern is one CTA (or one warpgroup) per (sequence, KV head, key split). Its query matrix has G x T
rows. For each key tile:

1. Load the K tile once into shared memory (and dequantize it once if the cache is compressed).
2. S = Q K^T for all G x T rows in one MMA pass, mask each row by its own causal limit (token t of a verify block
   sees `pos + t` keys).
3. Online softmax per row, then O += P V with the same V tile.
4. At the end, write per-row (max, sum, O) partials for the split merge.

How each project mapped rows to hardware:

- **Muse Spark (H200).** 16 query heads and 2 KV heads per GPU (TP8), head_dim 64, verify blocks of 8 tokens. For
  q_len 8, rows = 8 tokens x 8 heads = 64 = one wgmma M tile per KV head, one warpgroup per KV head. A CTA owns a
  KV-head pair (two warpgroups) so the full 128-byte cache row is used in one gather (see
  [kv-head-pair-full-cache-line](<./kv-head-pair-full-cache-line.md>)). For q_len 1 the 8 heads fill only 8 rows; the decode kernel in `fused.cu` uses
  mma.sync m16 tiles with rows 8-15 padded and skips their softmax. FA3 by contrast uses a 192-row tile, so 96% of
  its softmax work at q_len 1 and 67% at q_len 8 is on empty rows.
- **Nanbeige4.3-33B (RTX 5090).** 56 query heads, 8 KV heads (7:1), head_dim 128, 3-bit KV with a 2,592-row BF16
  ring of recent rows. `nb_attn_q3_gqa` takes 7 heads x up to 4 query positions = 28 WMMA rows (32 with padding),
  decodes each 64-key tile from 3-bit to BF16 into shared memory once, and runs QK and PV on BF16 WMMA with P split
  into hi/lo BF16 halves. Grid (8 KV heads, splits, ceil(t/4)), 256 threads, 48 KB shared memory, 512-token
  partitions merged by `nb_attn_merge`. It runs for steps of up to 9 rows once the position passes 2,048. The old
  kernel (`nb_attn_part`) ran one warp per query head over 128-key partitions, so each KV head's history was decoded
  7 times.
- **pocket-engine (Qwen3.5/3.8).** `attn_paged_g<G>` for G = 1, 2, 4, 6, 8 runs one block per (token, KV head)
  covering all G heads. Warps take interleaved key ranges, load four keys at a time, and keep one online-softmax
  state (max, sum, O) per head; the per-warp states merge through shared memory at the end. The merge buffers must
  fit in 48 KB, so larger G uses fewer warps. The E4M3 variant (`attn_paged8_g`) folds the per-slot scale into the
  dot product and the value sum; the output gate is fused. Planned next step: one block per (sequence, KV head)
  with rows = spec x G in a single m16 tile (spec <= 4, G = 4 fits 16), so verify reads K/V once instead of
  1 + drafts times, as HyperQwen's verify attention does.

## Why it fits the hardware and the model

KV bytes per step fall by G (and by T at verify). The packing pays most when G x T is close to the MMA tile height:
64 rows for a wgmma M tile, 16 for mma.sync. At q_len 1 with G = 8 a 64-row wgmma tile is mostly padding, which is
why the Muse decode path uses m16 mma.sync and the verify path uses wgmma. With a compressed KV cache (3-bit for
Nanbeige) the saving includes the dequantization work, not only the bytes.

## Results

| Project | Conditions | Result |
|---|---|---|
| Nanbeige (dsx fork) | RTX 5090, 16K-context retrieval decode | ~24 -> 30 tok/s, answer correct, no short-PPL regression |
| pocket-engine | Qwen3.5-9B, RTX 5090, with split-KV (the tested revision) | 76 tok/s decode after 64k and 32k prompts (was 17 and 28), 78 after 8k (was 57), near KV-read bandwidth |
| pocket-engine (planned) | 9B, 32k context, verify with drafts | estimate: ~1 GB of KV per sequence per step; re-reading it 3x costs ~1.7 ms at peak, so ~1.1 ms saved per long sequence per step |
| Modal FA4 report (external) | GQA packing | 7.1 -> 20.7 TFLOP/s |

Rejected alternatives on Muse Spark batch-1 decode (H200, ratios vs the packed kernel, paired replays):

| Variant | Ratio | Why it lost |
|---|---|---|
| 2:4 sparse FP16 MMA packing two heads, store-quarter merge | 0.766 | conversion/packing and local combine outweigh fewer MMA instructions |
| same, shared-atomic merge | 0.106 | shared-memory atomic bank contention |
| one head per CTA, four key quarters, direct publication | 0.580 | 4x RED work and ~2.6 us publication |
| same, local shared quarter sum | 0.973 | still loses |
| PV split across 32-dim output slices (two variants) | 0.936 / 0.959 | P exchange and longer lifetimes |
| whole-window FP32 SIMT CTAs per query head | 0.174-0.245 | scalar work, repeated KV service, only 16 CTAs |
| one-head sliding verify, flat / request-local | 0.802, 0.753 / 0.969, 0.909 | cold preparation and refills per extra CTA |

## Tradeoffs and pitfalls

- Splitting heads across more CTAs for parallelism keeps failing: each extra CTA pays its own cold prologue (page
  ids, query load, norm/RoPE) and adds merge or publication work, which costs more than it saves at batch 1.
- Padding waste: q_len 1 with G = 8 fills 8 of 64 wgmma rows. Use m16 tiles for decode or pack more tokens.
- pocket-engine's per-warp merge buffers cap warps at large G (48 KB limit). A G = 6 group on 8 warps also leaves
  warps idle unless rows are packed as (token, head) like FlashInfer's `packed_qo_len = qo_len * group_size`.
- Each row needs its own causal limit inside the packed tile (verify token t sees one more key than token t-1).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention/tree/main/hopper>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Making FlashAttention-4 faster for inference](<https://modal.com/blog/flash-attention-4-faster>)

## Related techniques

- [KV-head pair per CTA so each 128-byte cache row is consumed whole](<./kv-head-pair-full-cache-line.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<./split-kv-multi-query-verify-attention.md>)
- [INT8 QK and PV GQA decode attention](<./int8-gqa-decode-attention.md>)
- [Verify attention CTA and warpgroup work decomposition](<./attention-cta-decomposition-variants.md>)
- [XQA-style stage split for FP8 spec-dec verify attention: QK+softmax warpgroup, PV warpgroup, IO warps](<./xqa-stage-split-attention.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [Batch-1 sliding-window verify: one key tile per CTA](<./batch1-sliding-verify-one-tile-per-cta.md>)

<!-- END GENERATED REFERENCES -->
