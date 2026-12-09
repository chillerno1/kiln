---
id: amd-mfma-attention-transposed-scores
name: MFMA attention on AMD with transposed scores (S^T = K Q^T)
category: attention-kernels
secondary_categories:
  - prefill-batching
  - linear-attention-ssm
summary: On gfx942, compute attention scores transposed (S^T = K Q^T) on 16x16x16 bf16 MFMA so the
  score accumulators are already the B operand of O^T += V^T P^T and each lane rescales only its own
  query; decode takes 16 keys per MFMA tile with the next tile prefetched into registers, and dsx's
  MQA prompt attention gives one block per query covering all heads.
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - MFMA 16x16x16 bf16
  - 64-lane wavefronts
  - LDS transposed staging
  - wave-level __shfl_xor
model_features:
  - GQA group of 4 or 6 query heads per KV head
  - head dim 256
  - gated attention output
  - MQA (one KV head) sparse attention
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - gdn-decode-amd-gfx942-layouts
  - fp8-ocp-e4m3-vs-fnuz-on-amd
  - single-source-cuda-on-hip
  - amd-dpp-wave-reductions
  - split-kv-flash-decoding
  - split-kv-split-count-policy
  - gqa-packed-decode-attention
  - attention-output-gate-fused-epilogue
  - hipblaslt-tuning-override-table
  - gdn-chunked-wy-tensor-core-prefill
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "decode attn_paged_g6 at 27B, 64 in flight: 79 -> 21 us a call; 64-key split ranges +2-3% at
      32-64 in flight; prompt attention ~145 TFLOPS (~11% of peak)"
  - project: dsx
    status: default
    date: 2026-10-21
    result: unmeasured alone; FINDINGS-AMD credits prefill gains to 'the MFMA attention and async
      uploads' together
lineage:
  origin: Original to the project's pocket-engine and dsx sessions (project contributors). The
    transposed-score trick follows from the MFMA operand layout; no outside source is cited in the
    commits or transcripts. The general idea of computing S^T so P stays in registers as the next
    MMA's operand is common in flash-attention ports, but our sources name no donor.
  credit:
    - project contributors (pocket-engine sessions)
    - project contributors (dsx AMD port)
  confidence: high
  source_urls: []
---

## What it does

On AMD's CDNA3 (MI325X, gfx942) the matrix instruction is MFMA, run by a 64-lane wavefront. pocket-engine first ran
its CUDA attention kernels on AMD through an `mma.sync` emulation and a 32-lane shuffle tree per key; both were slow.
The rewrite uses native `v_mfma` 16x16x16 bf16 and computes attention scores transposed, S^T = K Q^T, instead of
S = Q K^T. With that orientation the score accumulators land in each lane in exactly the layout MFMA wants for the B
operand of the next product, O^T += V^T P^T, so probabilities never leave registers in prompt attention, and the
running max and sum of a query live in the lanes that hold that query's column.

Two kernels use it in pocket-engine (prompt attention and paged decode), and dsx's AMD path has a related MQA prompt
kernel for DeepSeek's sparse attention.

## How it works

**MFMA layout.** A 16x16x16 MFMA on a 64-lane wave gives each lane 4 accumulators. With lane = 16 * lq + lr
(lr = lane & 15, lq = lane >> 4), lane (lr, lq) holds rows 4*lq .. 4*lq+3 of column lr. If the A operand is K (rows =
keys) and the B operand is Q^T (columns = queries), then column lr is one query and the lane holds 4 consecutive keys
of that query's scores.

**Prompt attention (`attn_mfma_g<G>_t<NT>`, `amd/attention.cuh`).** Wave w takes 16 queries of query head w % G and
query tile w / G; a block covers G query heads of one KV head and NT query tiles (block size G * 64 * NT). Queries stay
in registers as B fragments (`qb[HEAD_DIM/16]`, 4 bf16 per lane per 16-dim slice), pre-multiplied by
softmax scale * log2(e) so the softmax uses `exp2`. For each 32-key tile (`AM_BN = 32`), the block copies K into LDS
row-major and V into LDS transposed (`sVt[dim][key]`, row stride AM_BN + 8 to stagger banks). Then:

1. `sc[kt] = mfma16(K fragment, qb[kd], sc[kt])` over 16 dims at a time gives S^T for 16 keys x 16 queries.
2. Causal and length masking set masked keys to -inf only on tiles that cross the diagonal or the end.
3. The row max for query lr needs only the 4 values in the lane plus two `__shfl_xor` (16 and 32) across the lq
   groups. The same for the sum. Each lane rescales only its own query's O.
4. The probabilities `sc[kt]` are packed to bf16 and used directly as the B operand:
   `o[dt] = mfma16(V^T fragment from sVt, pb, o[dt])` gives O^T for 16 dims x 16 queries.
5. The epilogue divides by l, rounds to bf16, multiplies by sigmoid(gate) read from the fused qkv row (see
   [attention-output-gate-fused-epilogue](<./attention-output-gate-fused-epilogue.md>)) and writes 4 dims per lane.

A wave skips the MFMA work for tiles past all its queries (`if (k0 > last) continue`) but still joins the block's
`__syncthreads` for the copies.

**Paged decode (`attn_decode_mfma`, `amd/attn_decode.cuh`).** One block per (token, KV head), keys split across the
block's waves, each with its own online softmax, merged at the end, as in the CUDA `attn_body`. Each wave takes 16
keys at a time: the lane loads key k0 + lr's 4 dims per 16-dim slice as the A fragment and the query heads of the
group sit in the B columns (heads past G are zero; G <= 16 is a static assert). One MFMA chain over HEAD_DIM/16
slices gives S^T for 16 keys x G heads. The probabilities then go through LDS (`sp[wave][16][G]`) to a scalar P V
product in which each lane owns 4 of the 256 output dims for every head and reads whole value rows (8 bytes a lane).
A `Tile` struct holds this lane's K fragments and 16 V row slices; `fetch(k0 + 16*NW, nxt)` loads the next tile into
registers before the current tile's math, a one-tile register prefetch. Slot addresses for V come from lane kk's
page-table lookup via `__shfl`, so the page table is read once per key.

**Split ranges.** AMD splits long decode contexts into ranges of at least 64 keys (`SPLIT_MIN_KEYS = 64` under the
`rocm` feature, 256 on CUDA; `POCKET_SPLIT_MIN_KEYS` overrides), because this kernel keeps few loads in flight per
wave and more, shorter ranges fill the 304 CUs.

**dsx attn_m.** DeepSeek-V4.1's sparse attention is MQA: one KV head shared by every query head. So one block per
query loads that query's indexer-selected KV rows once and computes all heads on MFMA with an online softmax.

**The same layout in GDN.** the tested revision also moved the chunked gated delta rule (`gdn_scan`, `gdn_prep`) to MFMA:
a wave keeps 32 state rows as accumulators, with K, D and the state's bf16 copy stored transposed in LDS so every
operand is one 8-byte load. See [gdn-decode-amd-gfx942-layouts](<../linear-attention-ssm/gdn-decode-amd-gfx942-layouts.md>) and [gdn-chunked-wy-tensor-core-prefill](<../linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md>).

## Why it fits the hardware and the model

MFMA's output layout puts a column in one lane group, so choosing the orientation where a column is one query makes
the softmax per-lane and makes the score accumulators reusable as the next B operand with only a bf16 pack. The
standard S = Q K^T orientation would need a register shuffle or an LDS round trip to turn the accumulator into an A
operand. On wave64 the shuffle tree per key that the CUDA decode kernel used (one 32-lane reduction per key) is
expensive; a 16-key MFMA replaces 16 reductions with a few matrix instructions.

Qwen3.5/3.8 full-attention layers have head dim 256 and GQA groups of 4-6, which fill the 16 query columns of the
decode MFMA only partly (the rest are zeros), so decode attention stays bandwidth-bound and the 16-key prefetch
matters more than MFMA utilization. Prompt attention at 16 queries per wave uses the MFMA fully but still reached only
~145 TFLOPS, about 11% of MI325X peak, because of scalar LDS copies, the V transpose done element by element, and
`__syncthreads` around every 32-key tile.

## Results

| project | kernel | conditions | result |
|---|---|---|---|
| pocket-engine | attn_paged_g6 decode ([revision omitted]) | Qwen3.8-27B, MI325X, 64 requests in flight | 79 -> 21 us a call |
| pocket-engine | 64-key split ranges (1165f2a) | 27B, MI325X, 32 and 64 in flight | +2-3% throughput |
| pocket-engine | gdn_scan + gdn_prep on MFMA (cc54ebd) | 4 x 512 tokens over 32 heads, MI325X | 339 us vs 1,774 us emulated mma.sync (scan 1,188 -> 123 us) |
| pocket-engine | whole engine after cc54ebd | Qwen3.5-9B bf16, MI325X, 1/8/16/32/64 requests | 158 / 1,005 / 1,713 / 2,403 / 3,100 tok/s vs vLLM 0.31.0 on the same GPU 207 / 772 / 1,263 / 2,046 / 3,273; 218 of 220 greedy picks match Transformers |
| pocket-engine | prompt attention attn_mfma | MI325X prefill | ~145 TFLOPS (~11% of peak), 28% of prefill time, named the next lever |
| dsx | attn_m MQA prompt attention ([revision omitted]) | DeepSeek-V4.1-Flash, MI325X | not measured alone |

The same commit routed hipBLAS to hipBLASLt (`ROCBLAS_USE_HIPBLASLT` unless already set), whose skinny tiles took
the LM head at 64 rows from 871 to 483 us; that gain is part of the whole-engine numbers above.

## Tradeoffs and pitfalls

- Decode MFMA wastes columns: with G = 4-6 query heads, 10-12 of the 16 B columns are zero. Fine while decode is
  bandwidth-bound.
- The decode kernel handles bf16 caches only; FP8 KV on AMD needs its own path (and OCP E4M3 vs FNUZ, see
  [fp8-ocp-e4m3-vs-fnuz-on-amd](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>)).
- Few loads in flight per wave is why splits drop to 64 keys on AMD; if the kernel gains deeper prefetch, that
  constant should be re-swept.
- Prompt attention is far from peak (~11%); the transpose of V into LDS element by element and per-tile block
  barriers are the obvious costs.
- Queries are scaled into log2 units before the bf16 pack in prompt attention, so Q fragments are rounded after
  scaling; the decode kernel instead keeps Q exact and applies the scale to the scores.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [AMD gfx942 GDN decode layouts with wide per-thread column groups](<../linear-attention-ssm/gdn-decode-amd-gfx942-layouts.md>)
- [OCP e4m3 vs FNUZ FP8 conversion across AMD generations](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>)
- [Single-source CUDA kernels on AMD via a hip_compat layer and per-backend primitive headers](<../hardware-os/single-source-cuda-on-hip.md>)
- [DPP lane permutes for wave reductions on CDNA](<../low-level-gpu/amd-dpp-wave-reductions.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<./attention-output-gate-fused-epilogue.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<../gemm-gemv/hipblaslt-tuning-override-table.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<../linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md>)

<!-- END GENERATED REFERENCES -->
