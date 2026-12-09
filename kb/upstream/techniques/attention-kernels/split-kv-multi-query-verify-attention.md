---
id: split-kv-multi-query-verify-attention
name: Split-KV tensor-core attention for multi-query speculative verify
category: attention-kernels
secondary_categories:
  - speculative
  - kv-cache
summary: FlashAttention-2 splits the KV sequence across blocks only for one-query decode, so the
  2-16 query rows of an MTP or draft verify step run on a few dozen blocks; a split-KV kernel that
  tiles the verify queries (and all query heads of a KV head) on tensor cores fills the GPU and
  keeps verify cost flat with context.
hardware:
  - RTX 3090 (sm_86)
  - CMP 170HX (sm_80)
  - Turing (sm_75, 64 KB shared memory per block)
hardware_features:
  - mma.sync.m16n8k16 FP16 tensor cores
  - Triton tl.dot
  - split-K partial reduction
  - CUDA graph capture with device-side position
model_features:
  - "GQA: 24 query heads / 4 KV heads, head dim 256 (Qwen3.8-27B)"
  - Qwen4 QSA full attention 16Q / 2KV, head dim 256, sparse top-512 blocks
  - Qwen3.8-27B GQA 6, partial RoPE 64, sigmoid output gate
  - MTP verify with 5 query tokens; DFlash2 block-8 / block-16 verify
models:
  - Qwen3.8-27B (W4A16 AutoRound, AWQ Twin-Turbo-709)
  - Qwen4-35B-A3B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - split-kv-flash-decoding
  - split-kv-split-count-policy
  - split-partial-layout
  - swap-ab-mma-sync-tiny-token-tiles
  - sparse-indexer-topk-selection
  - custom-paged-verify-attention-dflash
  - cuda-graphs-per-verify-width
  - gqa-packed-decode-attention
  - gqa-shared-flash-prefill-mma-sync
  - attention-output-gate-fused-epilogue
  - sort-free-small-k-topk-multiblock-softmax
projects:
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "RTX 3090, 5-query MTP verify: 57 -> 23 us per layer at 1.5K context, 1.3 ms -> 120 us at
      16K; batch 1 at 25K context, 8 / 16 / 32 query tokens: 250 / 583 / 1,132 us vs FA2 2,085 /
      2,053 / 1,997 us"
  - project: q4x
    status: default
    date: 2026-12-04
    result: "2x RTX 3090: qsa_attn_splitkv 341.3 -> 107.0 us/layer, df2_block_attn 242.2 -> 66.6
      us/layer; live decode at 6K prompt 81.7 -> 141.2 tok/s greedy (with GPU top-k verify)"
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured
lineage:
  origin: "HyperQwen (syv-ai, maintainer Mads Henrichsen / mhenrichsen, and contributors), a vLLM
    patch series for Qwen3.8-27B on one RTX 3090, wrote the Triton split-KV verify kernel; the
    split-KV idea itself is Flash-Decoding. q4x's tensor-core QSA version follows the same
    principle; seppia (sfumato-ai) PR #23 added a tensor-core split-KV QSA decode in parallel."
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - the project team (fork the project team/HyperQwen)
    - sfumato-ai (seppia)
    - Tri Dao et al. (Flash-Decoding)
    - q4x and q38x agent sessions
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2205.14135
    - https://github.com/sfumato-ai/seppia
    - https://github.com/syv-ai/HyperQwen
    - https://pytorch.org/blog/flash-decoding/
    - https://x.com/FraZuppichini/status/2128867971699261661
---

## What it does

Speculative decoding turns each decode step into a *verify* step: the target model scores the last accepted token
plus k draft tokens at once, so attention sees 5 query rows (MTP with k = 4) or 8 to 16 (DFlash2 blocks) per
request instead of one. FlashAttention-2 only splits the KV sequence across thread blocks when a request has exactly
one query token. With more, it falls back to one block per (request, head). For a 24-head model at batch 1 that is
24 blocks on the RTX 3090's 82 SMs, each walking the whole context serially. Verify attention then cost 57 us per
layer at 1.5K context and 1.3 ms at 16K (HyperQwen's measurement). A split-KV kernel built for several query rows
fixes it, and running the query rows on tensor cores keeps the extra rows almost free.

## How it works

**HyperQwen (Triton, inside vLLM 0.28).** `spec_decode_attn.py` gives every (request, KV head, query tile)
`NUM_SEGMENTS` blocks (16 by default). Each block takes a contiguous segment of the request's KV tiles, runs an
online-softmax loop with `tl.dot` over 64-token KV tiles, and stores a partial `(m, l, acc)` at flat index
`((req*Hq + head)*QMAX + i)*NSEG + seg`. A combine kernel merges the segments. The query rows of one request
(q_len x G of them, G = query heads per KV head) form the M dimension of the tile, so all heads sharing a KV head
and all verify tokens read each KV tile once. Later versions split those rows into tiles of `BLOCK_M` rows (64 by
default, 128 with 8 warps). Without the split the kernel was capped at `BLOCK_M // G` query tokens, and a 16-token
verify block fell back to FA2 and doubled the step at 25K context. Each extra query tile re-reads the request's KV
segment, so `BLOCK_M` is chosen to keep one tile wherever the register budget allows. At head dim 256 the
`[BLOCK_M, D]` accumulator needs 8 warps. Variants cover an int8 per-token-head KV cache, an FP8 cache (sm_89+),
FP16, and an int4 multi-query 3D variant for DFlash2. `spec-attn-smem-fit` halves the KV tile when Triton reports
OutOfResources, so the kernel also launches on Turing's 64 KB shared memory.

The CMP 170HX build adds a segment-count heuristic. With `VLLM_SPEC_ATTN_NSEG=0` the segment count adapts to the
captured batch size, aiming at ~64 blocks (`num_reqs * ntile * Hkv * segments`), rounded down to a power of two
because the combine uses `tl.arange(0, NSEG)`. `VLLM_SPEC_ATTN_MIN_BATCH` (default 4) skips the split path at 1-2
requests, where the extra combine launch lost to FA2. The same build uses 8 warps whenever D > 128 and a 64-token
KV tile at D = 256 (GA100 has 163 KB of shared memory per block against sm_86's 99 KB, so the 8-query shape fits). The request count is a captured constant under full CUDA
graphs, so this branch is replay-safe, which a branch on KV length would not be. Single-stream long context needs
`MIN_BATCH=0`.

**q4x (CUDA, Qwen4 QSA layers, 2x RTX 3090).** The old `qsa_attn_splitkv` looped one KV token at a time with a
`__syncthreads` per token, so verify cost grew linearly with context (230 tok/s at 37 tokens of context, 116 at
1.8K). The rewrite ([revision omitted]) runs on grid `(n_splits, 2 KV heads, T)` with 128-thread blocks. Each block handles
all 8 query heads sharing one KV head for one split and one query token, 16 KV tokens per iteration:

1. dequantize K[16, 256] and V[16, 256] once into 16 KB of shared memory (FP16, INT8 or NVFP4 cache);
2. compute `K[16,256] · Q[8,256]^T` with `mma.sync.m16n8k16`, with keys on M = 16 and the 8 heads on N = 8
   (the swap-AB shape that fits 8 GQA heads exactly);
3. run an online softmax over the 16 tokens (one rescale per 16 keys);
4. compute `P[8,16] · V[16,256]` on tensor cores and write `part_o`, `part_m`, `part_l` per split.

Sparse selection arrives as `sel_pos` / `n_sel` from the indexer (dense when `n_sel = -1`), and a device-side
`pos_ptr` lets one CUDA graph serve every position. The DFlash2 drafter's `df2_block_attn` got the same rewrite over
an FP16 drafter KV ring. In this layout each verify token is its own grid slice, so K/V is shared across heads but
not across verify tokens. HyperQwen shares it across both.

**q38x (CUDA, dense Qwen3.8-27B).** `gqa_q38_attn_splitkv_mma` uses the same structure with GQA 6 zero-padded to 8
for the MMA, on grid `(T, nkv, n_splits)` with `keys_per_split = ceil(total_keys / n_splits)`. A reduce kernel
(`gqa_q38_attn_reduce_gate`) fuses the merge with the sigmoid output gate. The same file holds the prefill side, a
tiled FlashAttention kernel (`gqa_q38_attn_prefill_mma`, BQ = BK = 16) with the sigmoid gate fused, and computes the
64-dim partial-RoPE angles in double precision (theta = 1e7) so long positions keep their accuracy.

## Why it fits the hardware and the model

The verify step's attention is a tiny-M problem: 5 to 16 query rows times G heads against thousands of keys. On
CUDA cores each extra query row multiplies the arithmetic. On tensor cores a 16x8 tile costs the same whether 5 or 8
of its rows are valid, so the extra verify tokens are nearly free once the KV tile is in shared memory. Splitting KV
fixes the other half: a single request at batch 1 cannot fill 82 SMs any other way. Head dim 256 makes both effects
larger, since every key costs 512 bytes of K plus 512 of V in FP16.

The split pays off only when the batch does not already fill the GPU. HyperQwen's `MIN_BATCH` and adaptive
segment count encode that: on a 170HX at 1-2 requests the extra combine launch lost to FA2. Single-stream long
context is the exception, where `MIN_BATCH=0` is needed or the request falls back to FA2 and loses the 64-token
KV tile's gain.

## Results

| Project | Hardware | Condition | Before | After |
|---|---|---|---|---|
| HyperQwen | RTX 3090 | 5-query MTP verify, per layer, 1.5K / 16K context | 57 us / 1.3 ms (FA2) | 23 / 120 us |
| HyperQwen | RTX 3090 | batch 1, 25K context, 8 / 16 / 32 query tokens, per layer | 2,085 / 2,053 / 1,997 us (FA2) | 250 / 583 / 1,132 us |
| HyperQwen | RTX 3090 | end to end with the sort-free sampler patch, default sampling | 90 / 98 tok/s | 93 / 99 tok/s (+4% claimed for the pair) |
| q4x | 2x RTX 3090 | qsa_attn_splitkv, 2,052 sparse NVFP4 KV, per layer | 341.3 us | 107.0 us |
| q4x | 2x RTX 3090 | df2_block_attn, 2,048-token FP16 ring, per layer | 242.2 us | 66.6 us |
| q4x | 2x RTX 3090 | live decode at a 6K prompt, greedy / T=1.0 thinking (with GPU top-k verify sampler) | 81.7 / 90.7 tok/s | 141.2 / 126.3 tok/s |
| q4x | 2x RTX 3090 | earlier GQA-8 shared-KV + split-KV DFlash2 step | n/a | 4K prefill 617.1 tok/s (+18.7%), DFlash2-Q8 143.2 tok/s |
| HyperQwen opt-170hx | CMP 170HX, DFlash2 k=7, single stream | verify step, 64-token vs 32-token KV tile, 32K / 128K / 192K / 256K context | 25.8 / 40.4 / 50.2 / 59.7 ms | 24.2 / 33.9 / 40.3 / 50.9 ms (+6% / +19% / +25% / +17%); 4K unchanged |
| HyperQwen opt-170hx | CMP 170HX | one layer, kv = 60K, q = 8 | 649.6 us (tile 32) | 455.9 us (tile 64) |
| HyperQwen opt-170hx | CMP 170HX, 32K input | steady-state verify step C4 / C8 (TILE=64, NSEG=16 vs stock TILE=32) | 49.8 / 80.8 ms | 43.3 / 70.0 ms; adaptive segments 4.6% slower at C8 (2 segments = 64 blocks left 10 of 74 SMs idle) |
| q38x | 2x RTX 3090 | gqa_q38 split-KV | n/a | not measured separately |

## Tradeoffs and pitfalls

- **Partial buffers must not move after graph capture.** HyperQwen allocates partials once for
  `VLLM_SPEC_DECODE_ATTN_QMAX` query tokens. An earlier version grew them when a small prefill chunk asked for a
  longer block, and the captured decode graph then read freed memory.
- **Cap query tokens per tile, but tile instead of falling back.** The `BLOCK_M // G` cap made lookup-augmented
  verify blocks longer than 7 tokens unaffordable until query-row tiling landed.
- **Branch only on graph-constant values.** The split/no-split choice keys on request count, which a full CUDA
  graph captures; a KV-length branch would freeze at capture time.
- **Int64 addressing.** `blk * stride_kb` (and the int8 scale strides) overflow int32 for high block IDs on large
  caches; the patch computes them in int64.
- **Shared memory per architecture.** The 64-token KV tile at D = 256 does not fit 64 KB on Turing, hence
  `spec-attn-smem-fit`.
- **Per-token barriers kill verify.** q4x's pre-rewrite kernel had a block barrier per KV token, which made verify
  cost linear in context; the tensor-core version amortizes one barrier over 16 keys.
- **Adaptive segment counts can under-fill the GPU.** On the 170HX at C8 and long context the adaptive rule picked
  2 segments (8 x 1 x 4 x 2 = 64 blocks), leaving 10 of 74 SMs idle, so the shipped config pins `NSEG=16`.
- **FlashInfer interaction.** HyperQwen notes FlashInfer was within 1.5% of FA2 for prefill at head dim 256 and that
  switching to it would cost the split-KV verify path at decode.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](<https://arxiv.org/abs/2205.14135>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Flash-Decoding for long-context inference - PyTorch](<https://pytorch.org/blog/flash-decoding/>)
- [Post by @FraZuppichini](<https://x.com/FraZuppichini/status/2128867971699261661>)

## Related techniques

- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<../gemm-gemv/swap-ab-mma-sync-tiny-token-tiles.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<./custom-paged-verify-attention-dflash.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<./attention-output-gate-fused-epilogue.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<../sampling/sort-free-small-k-topk-multiblock-softmax.md>)

<!-- END GENERATED REFERENCES -->
