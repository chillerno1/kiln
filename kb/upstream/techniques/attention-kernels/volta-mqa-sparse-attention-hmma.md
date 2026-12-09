---
id: volta-mqa-sparse-attention-hmma
name: MQA sparse attention as a GEMM on Volta m8n8k4 tensor cores (vattn_mma, then vattn2)
category: attention-kernels
secondary_categories:
  - gemm-gemv
  - low-level-gpu
summary: When one compressed KV row serves all 64 query heads as both key and value, a token's
  attention is a [64 x 512] x [512 x rows] product, so QK and PV run on fp16 HMMA with fp32
  accumulation; a later rewrite (vattn2) removed serialized dependent loads and constant-cache
  divergence and more than halved single-token attention time.
hardware:
  - V100-SXM2-32GB (sm_70)
  - DGX-1 8xV100
hardware_features:
  - mma.sync m8n8k4 fp16 -> fp32 (HMMA)
  - L2 sharing via grid ordering
  - memory-level parallelism (independent loads)
  - shared-memory LUT
  - bank-conflict padding (stride 17)
  - L1 prefetch
model_features:
  - "MQA: 64 query heads share one 512-dim KV head used as both key and value"
  - 128-token bf16 sliding window + top-512 compressed sparse rows chosen by an indexer
  - FP4 compressed KV rows (E2M1 + E4M3 scale per 16)
  - rope dim 64 with output rope undone in the merge
  - attention sinks
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - volta-m8n8k4-register-dequant-gemm
  - sm70-volta-port-without-cp-async
  - smem-lut-fp4-decode
  - shared-memory-bank-conflict-avoidance
  - model-native-fp4-compressed-kv-storage
  - split-kv-flash-decoding
  - split-partial-layout
  - last-arriver-split-merge-ticket
  - sparse-indexer-tensor-core-scoring
  - sparse-indexer-topk-selection
  - cuda-toolkit-pin-and-arch-fallbacks-volta
projects:
  - project: volta
    status: default
    date: 2026-10-22
    result: "vattn_mma (50457d9): 797 -> 292 us per layer at 32 tokens per GPU; 64 sessions 50.9 ms per
      step, adaptive drafts code 25.2 -> 27.2 tok/s per session. vattn2 (3f0c231): one-token HP
      attention 19.5 -> 14.2 us and merge 8.6 -> 7.3 us per layer; 64 sessions 42.7 -> 41.7 ms per
      step"
lineage:
  origin: The kernel is original to the project's Volta project (project contributors). The idea to
    run DeepSeek V4.1's batched sparse attention on HMMA came from a Volta research subagent's
    design notes on 2026-10-21, which pointed to SGLang's Triton sparse decode kernels as a starting
    point for a port; the vattn2 rewrite is original to the Volta Scout companion session's kernel
    lab.
  credit:
    - the project team
    - Claude (Volta session)
    - Claude (Volta Scout kernel lab)
    - SGLang authors (reference kernels)
    - DeepSeek (model and reference inference code)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/ops/attention/dsv4/triton_sparse_decode
    - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py
---

## What it does

DeepSeek-V4.1-Flash uses multi-query attention with one 512-dim compressed KV head shared by all 64 query heads,
and that one row is used as both the key and the value. Each token attends to a 128-token bf16 sliding window plus
up to 512 compressed rows (FP4: E2M1 values with an E4M3 scale per 16) that a sparse indexer picks. The Volta
engine serves this model on a DGX-1 with 8 V100s.

On V100 the first attention kernel (`vattn_tile5`) ran on CUDA cores. An nsys trace at 64 sessions with 3 drafts
showed the verify step at 107 ms with 32 tokens per GPU, attention 15.8 ms of it, and attention grew with the
number of tokens (2.2 ms at 8 tokens per GPU). Because every head reads the same row, a token's attention is a
dense matrix product: scores are `S = R Q^T` with R the [rows x 512] gathered KV and Q the [64 x 512] queries, and
the output is `O^T += R^T P^T`. That is tensor-core work, and DESIGN.md had already priced sparse attention at about
390 FLOP per byte on Volta, well above the V100's balance point, so it is compute-bound there.

`vattn_mma` moved both products onto `mma.sync.m8n8k4` fp16 with fp32 accumulation. `vattn2` is a bit-identical
rewrite of the same arithmetic that removes latency chains inside each block.

## How it works

### vattn_mma (the tested revision)

- The row list per token is the sliding window plus the indexer's top-512 compressed rows. Rows are split into
  160-row splits; each split writes a partial (running max M, sum L and unnormalized O), and `vattn_merge_rope`
  combines the splits and undoes the output rope (rope dim 64).
- A block owns one split for 16 heads of one token. It stages a 32-row tile of R in shared memory (only the row
  tile is staged, so two blocks fit per SM), computes `S = R Q^T` for its 16 heads with m8n8k4, runs the online
  softmax over the tile, then accumulates `O^T += R^T P^T`, again with m8n8k4. The same staged tile feeds both
  products because K and V are the same row.
- The grid puts a token's four head groups (4 x 16 = 64 heads) in adjacent blocks, so the four blocks that read
  the same rows run close together and share them through L2 instead of each pulling them from DRAM.
- Splits, the online softmax and the partial layout are unchanged from `vattn_tile5`, so the merge kernel did not
  change. `VOLTA_ATTN=tile5` selects the old CUDA-core kernel (engine/src/volta.rs).

### vattn2 (commit [revision omitted], from Volta Scout's lab)

Same signature, grid and arithmetic as `vattn_mma`; the lab compared outputs bit for bit at 8 and 64 heads and 1,
8 and 64 tokens.

1. Row loads, most of the gain. Each thread loads 8 row pieces. The old loop did index load, then row load, 8
   times in series, so a block paid about 16 dependent memory latencies (rows phase 10.4 us at one token). Now all
   8 indices load together, then all 8 row pieces, then the decode: rows phase 3.0-3.5 us.
2. FP4 decode without `__constant__`. The E2M1 value table was indexed per lane, which serializes divergent
   constant-cache reads. vattn2 builds a 256-entry half2 table (both nibbles of a byte) arithmetically in shared
   memory. The E4M3 scale goes straight to fp32 bits without `ldexpf`. E2M1 and E4M3 values are exact in fp16 and
   so is their product (at most 6 significant bits), so the fp16 multiply equals the reference's fp32 product
   rounded to half.
3. With 8 heads (the head-parallel mode, where each GPU holds 8 of the 64 heads), the padding head group's warps
   used to compute scores and PV for 8 zero heads; they now skip both.
4. The softmax score tile is padded to stride 17 to avoid 16-way shared-memory bank conflicts.
5. Partials are staged through the now-free row tile and stored as 8-byte vectors along each head's dims instead
   of scattering every store over 8 heads.
6. q is prefetched into L1 at the start; the `VA2_QS` build instead stages q in shared memory (scores phase
   1.4 -> 0.8 us), which is only worth it at one token.
7. `vmerge2` loads every split's (M, L) and partial at once instead of in two dependent loops (6.2 -> 3.5 us at
   20 splits). It is slower than `vattn_merge_rope` at 4-5 splits, so the engine uses it only from 10 splits up.

A day later (f875418, 2026-10-23) the head-parallel chain for up to 8 tokens was cut from five launches
(`vkv_store`, `vq16_rope`, `vattn2`, `vmerge2`, `vfp8_xh`) to two (`vac_pro`, `vattn2t`), where the last block per
head merges through per-token tickets; `VOLTA_ATTN_FUSE=0` turns it off.

## Why it fits the hardware and the model

The trick depends on MQA with a single shared KV head that doubles as value: every one of the 64 heads reuses each
loaded row twice, so arithmetic intensity is high enough that V100's CUDA cores, not its HBM, are the limit. V100
has only the first-generation `m8n8k4` HMMA and no `cp.async`, so the kernel stages the row tile with ordinary
loads and keeps the tile small enough for two blocks per SM. With GQA or MHA (fewer heads per KV row) or with
separate K and V, the reuse per row drops and the case for tensor cores weakens. At one token per step the matmul
is small and the kernel becomes latency-bound on loads and the merge, which is what vattn2 attacked.

## Results

All numbers on V100-SXM2-32GB.

| change | conditions | before -> after |
|---|---|---|
| vattn_mma vs vattn_tile5 | tests/attn_test.cu, 32 tokens per GPU | 797 -> 292 us per layer (2.7x); matches CUDA-core kernel to 1e-3 (outputs up to 0.16) |
| vattn_mma in the engine | 64 sessions, adaptive drafts | 50.9 ms per step; code 25.2 -> 27.2 tok/s per session, prose 17.6 -> 18.2; KL 0.127 |
| vattn2 + vmerge2 (lab, attention + merge) | 8 heads, 1 token | 19.5 + 7.3 = 27.3 -> 7.7 + 3.5 = 11.5 us |
| | 64 heads, 1 token | 32.1 -> 14.7 us |
| | 8 heads, 8 tokens | 43.4 -> 18.2 us |
| | 64 heads, 8 tokens | 118.9 -> 56.8 us |
| | 8 heads, 64 tokens | 202.9 -> 89.8 us |
| | 64 heads, 64 tokens | 774.0 -> 435.4 us |
| vattn2 in the engine | head-parallel, one token, GPU0 trace | attention 19.5 -> 14.2 us, merge 8.6 -> 7.3 us per layer (lab predicted 7.7 / 3.5) |
| | steady state | 64 sessions 42.7 -> 41.7 ms; HP 4 sessions with drafts 35.7 -> 35.2 ms; one session 13.2 -> 13.1 ms; KL 0.132 (HP), 0.126 (DP) |
| vac_pro + vattn2t fusion (f875418) | head-parallel, 1 session | 11.34 -> 11.05 ms per step; KL 0.1317 |

The lab's per-block phase breakdown at one token (8 heads) after vattn2: rows 3.0 us, scores 1.4 us (0.8 with
VA2_QS), softmax 0.8, PV 0.75, partial store 1.3; the merge is a separate 0.8 us launch plus 1.8 us of loads. The
8 us target at one token was not met. Built with `VA2_QS=1`, one token ran 11.4 / 14.1 us (8 / 64 heads) against a
reference of 23.1 / 27.2 us in that run. Volta Main's estimate for the whole five-launch head-parallel chain at one
token was a ~6 us floor against ~34 us plus gaps measured (`REPORT_ATTNCHAIN.md`), which is what led to the
f875418 fusion.

Tried in the lab and not kept: a fused in-kernel merge (vattn2f, last H blocks merge after a ticket wait):
correct and self-resetting over 600 launches, but 12.6 / 15.0 us, no faster, because it pays the same ~3 us of L2
loads and needs the whole grid resident. Four independent score chains, and splitting k across the 8-head warps:
no faster and they re-associate the score sum (bf16-ulp differences). A 4-way dim split of the merge (vmerge3): no
faster.

## Tradeoffs and pitfalls

- VA2_QS adds 16.6 KB of shared memory and lowers occupancy at 8 or more tokens; use it at one token only.
- Run-to-run noise on the shared lab GPU was about +-1-3 us, so compare within one run.
- The lab's engine prediction overshot: 7.7 / 3.5 us in the lab became 14.2 / 7.3 us in the engine trace.
- Measured limits that bound further gains: per-SM L2 read throughput about 20-24 bytes per cycle (l2bw.cu), so
  moving 16-32 KB of partials costs 1-2 us; dependent L2 latency about 270 cycles (l2lat.cu); an empty kernel in a
  graph costs 0.8 us. Reaching 8 us at one token needs less data per SM, not shorter chains.
- fp16 partials would halve the partial store and merge reads but break bit identity; not tried. The report also
  suggests folding the merge into the next consumer (`wo_a`) to remove its 0.8 us launch.
- The megakernel path kept vattn_mma's body when vattn2 landed.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sgl-project/sglang](<https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/ops/attention/dsv4/triton_sparse_decode>)
- [deepseek-ai/DeepSeek-V4.1-Flash-1017](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py>)

## Related techniques

- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)](<../low-level-gpu/sm70-volta-port-without-cp-async.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<../quant-weights/smem-lut-fp4-decode.md>)
- [Shared-memory bank-conflict removal by padding or per-bank replication](<../low-level-gpu/shared-memory-bank-conflict-avoidance.md>)
- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<../kv-cache/model-native-fp4-compressed-kv-storage.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Pin CUDA 12.9 for sm_70 and guard Ampere-only kernels with fallbacks](<../hardware-os/cuda-toolkit-pin-and-arch-fallbacks-volta.md>)

<!-- END GENERATED REFERENCES -->
