---
id: sparse-indexer-tensor-core-scoring
name: Sparse-attention indexer scoring on tensor cores
category: attention-kernels
secondary_categories:
  - gemm-gemv
  - model-specific
summary: The lightning indexer of a sparse-attention model scores every pooled or compressed key
  against a few indexer heads, so its cost grows with context while attention does not; computing
  those scores as FP16 MMA tiles (many indexer query rows against a block of keys decoded once into
  shared memory) shares each key's traffic across heads and tokens, which made Volta's DeepSeek V4.1
  indexer 5.7x faster (49.9 -> 8.7 ms at 131K keys x 64 tokens on V100) and cut q4x's pooled-key
  reads 16x.
hardware:
  - V100-SXM2-32GB (sm_70)
  - RTX 3090 (sm_86) x2 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4, no P2P)
hardware_features:
  - mma.sync m8n8k4 (Volta HMMA)
  - mma.sync m16n8k16 FP16 with FP32 accumulate
  - ldmatrix.x4
  - padded shared-memory rows for conflict-free ldmatrix
model_features:
  - "DSA-style indexer: 32 heads x 128 dims, ReLU-weighted scores, FP4 keys with E8M0 scale per 32,
    top-512 (DeepSeek V4.1)"
  - "QSA indexer: 4 query heads + 1 key head x 128 dims, keys pooled in 4-token blocks, top-512
    blocks (Qwen4)"
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: compute
related:
  - sparse-indexer-topk-selection
  - indexer-block-scorer-queries-in-registers
  - sparse-indexer-reuse-across-draft-steps
  - qwen-sparse-attention-qsa
  - sparse-attention-tensor-core-prefill
  - volta-mqa-sparse-attention-hmma
  - volta-m8n8k4-register-dequant-gemm
  - model-native-fp4-compressed-kv-storage
projects:
  - project: volta
    status: default
    date: 2026-10-22
    result: "V100: 49.9 -> 8.7 ms at 131K keys x 64 tokens (5.7x), scores equal to 3e-5; 8 sessions x
      64K prompts: prefill 1,863 -> 2,488 tok/s, decode 56 -> 70.6 tok/s per session with drafts, KL
      0.127"
  - project: q4x
    status: default
    date: 2026-12-05
    result: idx_pooled_k read once per 16 queries x 4 heads instead of per query (16x less global
      traffic); no end-to-end number recorded
lineage:
  origin: Volta's vindexer_mma is original to the project's Volta engine (designed in the Volta Main
    Claude session and documented in DESIGN.md and the commit message). The q4x tensor-core indexer
    landed in q4x v0.1.1 after the agent read sfumato-ai's seppia, a bare-metal C++/CUDA sm_86 Qwen4
    engine that @FraZuppichini pointed the project team to, along with simplexai-labs' PolyStrata
    and alesha-pro's Strata fork; the record does not say which of them had a tensor-core indexer.
  credit:
    - project contributors (Volta Main session)
    - sfumato-ai (seppia)
    - "@FraZuppichini"
    - simplexai-labs (PolyStrata)
    - alesha-pro / @superalesha (Strata fork)
    - project contributors (q4x)
  confidence: medium
  source_urls:
    - https://github.com/alesha-pro/Strata
    - https://github.com/sfumato-ai/seppia.git
    - https://github.com/sfumato-ai/seppia/pull/17
    - https://x.com/FraZuppichini/status/2128867971699261661
---

## What it does

Sparse attention in DeepSeek V4.1 and Qwen4 keeps attention per token constant (a window plus 512 selected rows or
blocks), but the selection is made by an indexer that scores every compressed or pooled key in the context. At long
context the indexer becomes the part that grows: in Volta at 40K context the CUDA-core indexer took 99 ms of a
294 ms prefill step (64 tokens per GPU).

The scores are a small matrix product followed by a cheap reduction: for token t and key s,
`score[t][s] = sum_h w[t][h] * relu(q[t][h] . k[s])`. Written as MMA tiles, each key block is loaded and decoded once
into shared memory and multiplied against many indexer query rows (heads of one token, or heads of 16 tokens), so
the per-key memory and dot-product cost is shared.

## How it works

**Volta `vindexer_mma` (DeepSeek V4.1, 32 heads x 128 dims, V100).** Grid (ceil(n_max / 128), T), block 256 (8
warps). Each block handles one token and 128 keys:

1. Convert the token's 32 x 128 indexer query to fp16 in shared memory (`Qs`, row stride 136 halves) and load the
   32 head weights.
2. Decode 128 FP4 keys into fp16 in shared memory (`Ks`, stride 136). Each key row is 68 bytes: 64 code bytes plus
   4 E8M0 scales (one per 32 dims); each thread decodes 8 dims through an E2M1 table times `2^(e-127)`. Keys past the
   visible count are zero.
3. Warp `wp` takes key group `wp >> 1` (32 keys) and head half `wp & 1` (16 heads) and computes S[32 keys][16 heads]
   with `mma.m8n8k4` (fp16 in, fp32 accumulate), stepping k by 4 over the 128 dims.
4. Per key: sum over the warp's 16 heads of `w * relu(s)` within the warp, then combine the two head halves through
   shared memory and write the score used for top-512 selection.

The CUDA-core version it replaced did 32 dependent warp reductions per key.

**q4x `qsa_indexer_score_tc` (Qwen4 QSA, 4 query heads + 1 key head x 128 dims, RTX 3090).** Grid
(ceil(max_blocks_visible / 64), ceil(T / 16)), block 128 (4 warps), `__launch_bounds__(128, 3)`. Each CTA covers 16
query tokens against 64 pooled key blocks:

1. If the newest token in the tile sees at most 512 blocks, return: every block is selected and no scoring is needed.
2. Load 64 pooled-K rows (`idx_pooled_k[64][128]`, fp16) into `s_k[64][136]` once (17,408 B); the +8 padding makes
   `ldmatrix.x4` conflict-free.
3. For each of the 4 indexer heads: load the 16 tokens' query rows for that head, pre-scaled by `1/sqrt(128)` and
   converted to fp16, into `s_q[16][136]`; each warp runs 8 k-steps of `mma.sync.m16n8k16` for its 16 key blocks (two
   n8 halves), then adds `relu` of the result into per-thread totals.
4. Write the 16 x 64 score tile, masked per token by how many blocks that token can see (causal).

Grid-stride over key blocks keeps the grid at <=128 X-blocks even at 1M context. A device-side `pos_ptr` lets the
kernel be captured in a static CUDA graph. The scalar `qsa_indexer_score` stays for T < 4. Top-512 selection then
runs as a radix select over the float score bits (scores are >= 0, so float bits order like integers).

## Why it fits the hardware and the model

The indexer's K dimension (128) and head counts (4 or 32) are small, but the key count is large and every key is
read once per scoring pass. On the CUDA-core path each key's bytes and the reduction work are paid per token and per
head; an MMA tile pays them once per tile. Volta shares a decoded key across 32 heads of one token; q4x shares a
pooled-key row across 16 tokens x 4 heads, which is the 16x traffic cut. Prefill and verify (T >= 4 in q4x, 64
tokens per GPU in Volta prefill) supply the extra rows; at single-token decode q4x keeps the scalar kernel because
there are only 4 query rows to share.

## Results

| project | conditions | before -> after |
|---|---|---|
| volta | V100, `tests/indexer_test.cu`, 131K keys x 64 tokens | 49.9 -> 8.7 ms (5.7x), scores equal to 3e-5 |
| volta | 8 sessions (one per V100), 64K-token prompts, drafts on | prefill 1,863 -> 2,488 tok/s total; decode 56 -> 70.6 tok/s per session; KL 0.127 |
| q4x | RTX 3090, Qwen4 QSA indexer | 16x less `idx_pooled_k` traffic; end-to-end not separately measured |

For comparison, the qfnx engine (Qwen3.8-Flash-Next), which carries its own `qsa_indexer_score_tc`, reports its
indexer going from 0.65 to 0.07 ms in the T = 4096 sparse prefill benchmark after it began scoring up to 1,024
tokens per pass instead of 64, at up to 16 MiB of scratch per QSA layer set (qfnx transcript
`[local path]` L6736).

seppia, the engine whose source the q4x agent read, was summarized in that session as a bare-metal C++/CUDA
sm_86 / sm_89 Qwen4 engine at 598 tok/s on code with DFlash2 and 7.6K-8.8K tok/s cold prefill on one RTX 3090 with
`UD-IQ4_XS` (agent summary at transcript L23711; @FraZuppichini's tweet itself said "around 200/300 tps on 3090
(SINGLE) using UD-IQ4_XS"). Those are whole-engine figures, not indexer measurements.

## Tradeoffs and pitfalls

- FP16 inputs: Volta decodes FP4 keys exactly into fp16 (E2M1 values times a power of two) and matched the
  reference to 3e-5; q4x rounds the f32 indexer queries to fp16 after scaling. Top-k selection is sensitive to
  near-ties, so check the selected set, not only score error.
- Skip the kernel when the visible block count is at most the top-k budget; q4x returns early per tile.
- The causal mask differs per token inside a 16-token tile; mask on write, not by shortening the tile.
- Small-T cases (decode) do not fill an M = 16 tile with tokens; keep a scalar or head-only path for them.
- Volta's grid has one token per block, so its key decode is repeated per token; batching tokens per block, as q4x
  does, would cut that further.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia.git>)
- [Tensor-Core GDN WY, INT8 IQ4_XS/Q4_K MoE WGEMM, and FP8 dense GGUF prefill](<https://github.com/sfumato-ai/seppia/pull/17>)
- [Post by @FraZuppichini](<https://x.com/FraZuppichini/status/2128867971699261661>)

## Related techniques

- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Indexer block scorer with verify-window queries held in registers](<./indexer-block-scorer-queries-in-registers.md>)
- [Reuse sparse-attention indexer selections across MTP draft steps](<./sparse-indexer-reuse-across-draft-steps.md>)
- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [MQA sparse attention as a GEMM on Volta m8n8k4 tensor cores (vattn_mma, then vattn2)](<./volta-mqa-sparse-attention-hmma.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<../kv-cache/model-native-fp4-compressed-kv-storage.md>)

<!-- END GENERATED REFERENCES -->
