---
id: gqa-shared-flash-prefill-mma-sync
name: FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - numerics
summary: A prompt-attention block holds several query tiles' worth of the heads of one GQA group, so
  every K/V tile staged into shared memory (cp.async or a dequantizing load) serves all of them;
  over a quantized KV cache, P can be split into hi and lo BF16 halves so PV on BF16 tensor cores
  stays near FP32 accuracy.
hardware:
  - RTX 5090 (sm_120)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
hardware_features:
  - mma.sync m16n8k16 BF16
  - WMMA BF16 m16n16k16
  - cp.async double buffering
  - 99 KB shared memory per block (sm_120)
  - shared-memory reuse for two CTAs per SM
model_features:
  - GQA groups of 4/6 (Qwen3.5/3.8, head_dim 256)
  - GQA 7:1 (Nanbeige4.3, head_dim 128)
  - 3-bit KV cache with a BF16 recent ring
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Nanbeige4.3-33B
bottleneck: compute
related:
  - gqa-packed-decode-attention
  - int8-qk-sageattention-prefill
  - query-in-registers-mma-fragments
  - lazy-online-softmax-rescaling
  - gqa-cluster-tma-multicast
  - fa4-tcgen05-attention-tmem
  - launch-bounds-register-cap-occupancy
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "Qwen3.5-9B, RTX 5090: 64k first token 24.1 -> 10.7 s (first flash kernel), then 8.6 -> 7.9
      s (8 query tiles per block); group of 4 kernel 85 -> 115 TFLOPS (cuBLAS 211)"
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: "RTX 5090, Nanbeige4.3-33B prefill: 1,811 tok/s at 4K and 494 at 16K after the first
      tensor-core kernel; K->V shared-memory reuse 2,610 tok/s at 4K; later 3,209 at 4K and 956 at
      16K"
lineage:
  origin: FlashAttention-2's algorithm (online softmax, P fed from the S accumulators into the PV
    MMA); GQA tile sharing and (token, head) row packing as in FlashInfer's prefill. The hi/lo BF16
    split of P and the K->V shared-memory reuse were written by the Codex agent on the Nanbeige
    branch; the pocket-engine kernels by project contributors.
  credit:
    - Tri Dao (FlashAttention-2)
    - FlashInfer team
    - gau-nernst (FA on RTX 5090)
    - SageAttention authors (Tsinghua THU-ML)
    - project contributors (pocket-engine)
    - Codex agent (Nanbeige branch)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2307.08691
    - https://arxiv.org/abs/2411.10958
    - https://arxiv.org/abs/2505.21136
    - https://arxiv.org/abs/2507.10789
    - https://gau-nernst.github.io/fa-5090/
---

## What it does

Prompt (prefill) attention is compute-bound, but a GQA kernel that runs one query head per block still pays for
re-loading the same K/V tiles G times and, more importantly on RTX cards, may not have enough warps resident to
hide latency. The technique is a FlashAttention-2-style kernel on `mma.sync` (or WMMA) where one block covers the
query heads of one GQA group, often several query tiles of them, and every K/V tile loaded into shared memory is
used by all of those heads.

Two projects built it: pocket-engine for Qwen3.5/3.8 (head_dim 256, groups of 4 and 6) over a paged BF16 or E4M3
cache, and the dsx Nanbeige branch for Nanbeige4.3-33B (head_dim 128, 7:1 GQA) over a 3-bit KV cache.

## How it works

**pocket-engine, three steps (all 2026-10-13):**

1. `attn_flash` (b923ce2): 4 warps per (sequence, query head, 64 queries) stream 32 keys at a time from the paged
   cache (converting E4M3 for `--kv-fp8`), compute S = QK^T and PV on mma.sync with an online softmax, and feed P to
   the second MMA directly from the first MMA's accumulator registers as A fragments. Decode rows in the same step
   stay on paged decode attention.
2. GQA sharing (5ec308b): one warp per query head of the group reads each 16-key tile once from shared memory,
   double-buffered with cp.async, instead of every head fetching its own copy.
3. Several query tiles per block ([revision omitted]): a block of 16 query tokens of one KV head used 68 KB of shared memory,
   so only one 4-warp block fit per SM on an RTX 5090. Blocks now take 8 query tiles' worth of heads (8 warps,
   99 KB) for groups 1, 2, 4, 8, all sharing each K/V tile, and warps skip key tiles past their queries (causal).
   The kernel family is `attn_group_g<G>_t<NT>_k<BN>`.

**Nanbeige `nb_attn_q3_tc`:** one CTA per (query head, 2,048-key partition, 32-query tile), 256 threads. Each 64-key
tile is loaded from the 3-bit cache (50 bytes per row: 48 bytes of codes plus a scale) or, for recent positions,
from a 2,592-row BF16 ring, converted to BF16 into shared memory with a row stride of 144 elements (padding against
bank conflicts). QK^T runs on BF16 WMMA m16n16k16. The softmax writes each probability as two BF16 values,
`hi = bf16(p)` and `lo = bf16(p - hi)`, and PV runs two MMAs per fragment (hi x V, then lo x V) so the product keeps
about 16 mantissa bits instead of 8. Because K is dead once S is computed, V is loaded into the same shared-memory
buffer; that cut the footprint to 48 KB so two CTAs fit per SM. Prefill launches it in 512-query chunks with grid
(56 heads, splits, ceil(n/32)).

## Why it fits the hardware and the model

Head dim 256 makes Q and K/V tiles large, so on sm_120 (99 KB per block, 128 KB per SM) the number of resident
warps, not the math, limits throughput. Sharing tiles across a group lets one block carry more warps for the same
shared memory. On a 3-bit cache, the dequantization of each tile is expensive, so doing it once per group matters
as much as the bytes. The hi/lo split exists because BF16 P (8 mantissa bits) over many keys loses accuracy against
an FP32 reference; it doubles PV MMA work, which is cheap next to QK at head dim 128.

## Results

| Project | Conditions | Before | After |
|---|---|---|---|
| pocket-engine attn_flash | Qwen3.5-9B, RTX 5090, 64k prompt, time to first token | 24.1 s (decode kernel for prompts) | 10.7 s |
| pocket-engine attn_flash | same, 32k prompt | 7.2 s | 3.8 s |
| pocket-engine 8 query tiles/block | kernel alone, group of 4 | 85 TFLOPS | 115 TFLOPS (cuBLAS GEMM reaches 211) |
| pocket-engine 8 query tiles/block | 9B 64k prompt TTFT | 8.6 s | 7.9 s |
| Nanbeige nb_attn_q3_tc | RTX 5090 prefill, first tensor-core version | 413-437 tok/s at 16K | 1,811 tok/s at 4K, 494 at 16K |
| Nanbeige K->V smem reuse | 4K prefill | 1,811 tok/s | 2,610 tok/s |
| Nanbeige later attention path | 4K / 16K prefill | | 3,209 / 956 tok/s |

Planned and not built (pocket-engine advisor, 2026-10-13, estimates only): pack rows as (token r/G, head r%G) so a
G = 6 group fills 8 warps (est. 108 -> ~140 TFLOPS); a persistent grid with an atomic tile counter, longest tiles
first, because 512 one-per-SM blocks on 170 SMs are 3.01 waves (at most 75% efficiency), up to 1.33x; and
SageAttention2-style FP8 QK^T/PV (`mma.sync kind::f8f6f4 m16n8k32 e4m3`, 419 TFLOPS on the 5090, with per-key
scales applied after the MMA, P scaled and converted to E4M3, V^T via `ldmatrix .trans.b8`) for `--kv-fp8`, est.
1.6-2x on the attention share; SageAttention2++'s FP16 accumulation would reach the 838 TFLOPS rate. The advisor's
caveat: the FP8 MMA's "FP32" accumulator is only about FP22 on Ada/Hopper. For RTX 50 rates the advisor also read
the Blackwell microbenchmark paper ([arXiv 2507.10789](https://arxiv.org/abs/2507.10789)). The same brief suggested a 128-byte swizzle instead of padding (the
largest single gain in gau-nernst's FA-5090 work) and separate cp.async groups for K and V. The RTX 5090 kernel was
then at 115-141 TFLOPS against FA2's 167-174 and FA-5090's 197.7.

## Tradeoffs and pitfalls

- SM120 WMMA accumulator fragment element mapping had to be measured on the GPU (`experiments/20261025-goal/wmma-map.cu`, checked against `load_matrix_sync`) before the per-row rescale of the accumulator could be written; do not assume the Ampere mapping.
- G = 6 on a 4-sub-partition SM leaves capacity unused (~75% cap per the advisor) unless rows are packed as
  (token, head).
- The hi/lo P split doubles PV MMAs. It is the accuracy-preserving default on Nanbeige; the INT8 variants in
  [int8-qk-sageattention-prefill](<./int8-qk-sageattention-prefill.md>) trade that accuracy back for speed.
- Reusing K's shared memory for V forces a barrier between QK/softmax and the V load, so K and V loads cannot
  overlap within a tile. On Nanbeige the occupancy gain (two CTAs per SM) was worth more.
- With `--kv-fp8`, pocket-engine's batching test compares scores rather than exact tokens, because rounding K/V
  magnifies batch-shape differences.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](<https://arxiv.org/abs/2307.08691>)
- [SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization](<https://arxiv.org/abs/2411.10958>)
- [SageAttention2++: A More Efficient Implementation of SageAttention2](<https://arxiv.org/abs/2505.21136>)
- [Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks](<https://arxiv.org/abs/2507.10789>)
- [Writing Speed-of-Light Flash Attention for 5090 in CUDA C++](<https://gau-nernst.github.io/fa-5090/>)

## Related techniques

- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [SageAttention-style INT8 QK prefill attention](<./int8-qk-sageattention-prefill.md>)
- [Keep the attention query resident in registers as MMA fragments](<./query-in-registers-mma-fragments.md>)
- [Lazy online-softmax rescaling with a stale max](<../numerics/lazy-online-softmax-rescaling.md>)
- [Share K/V tiles across a GQA group's CTAs with cluster TMA multicast](<./gqa-cluster-tma-multicast.md>)
- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<./fa4-tcgen05-attention-tmem.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)

<!-- END GENERATED REFERENCES -->
