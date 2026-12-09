---
id: hot-expert-grid-split
name: Hot-expert grid.z split for skewed prefill
category: moe
secondary_categories:
  - prefill-batching
  - gemm-gemv
summary: Launch the grouped prefill expert kernel with gridDim.z = 4 and stride each expert's 64-row
  token blocks across the four z slices, so a heavily routed expert is processed by four times as
  many CTAs instead of serializing on one column of the grid while the rest of the GPU idles.
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - mma.sync m16n8k16 FP16 tensor cores
  - cp.async 16-byte copies
  - 3D grid (blockIdx.z)
model_features:
  - MoE top-8 of 256 routed experts
  - Zipf-skewed expert token counts at prefill
  - EXL3 trellis-quantized experts (mul1, k2 10/12)
models:
  - Qwen4-35B-A3B
bottleneck: compute
related:
  - unique-expert-dedup-token-grouping
  - heaviest-first-atomic-moe-work-queue
  - moe-last-wave-tail-splitting
  - per-expert-token-tile-selection
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - exl3-trellis-mma-decode-gemv
  - exl3-qtip-trellis-quant
  - moe-expert-split-across-gpus
  - large-prefill-chunk-size
  - dual-3090-hybrid-moe-deployment-recipe
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: "Part of the N64/M64 prefill kernel change: MoE expert GEMM 348.4 -> 142.3 ms on GPU0 and
      260.4 -> 124.1 ms on GPU1 for a 4,096-token prefill in 2,048-token chunks (2x RTX 3090); the
      grid.z split was not measured on its own"
lineage:
  origin: "Original to q4x: no external source is cited in the repo, its docs or the harvest
    transcript. Splitting the M dimension of a skewed grouped GEMM over more CTAs is a common
    load-balancing move; the specific grid.z striding is q4x's."
  credit:
    - the project's q4x agents
  confidence: medium
  source_urls: []
---

## What it does

At prefill the tokens of a chunk are routed unevenly: expert token counts follow a roughly Zipf distribution, so a
few experts receive hundreds of the chunk's routes and most receive a handful. q4x's grouped prefill expert kernel
gives each unique expert one column of the grid (`blockIdx.y`) and each 64-output-row slab of the weight matrix one
CTA (`blockIdx.x`). Without a split, the CTAs for a hot expert loop over all of its token blocks one after another,
and the launch ends only when that longest column finishes.

The kernel is launched with `gridDim.z = 4` instead. Slice `z` starts at token row `z * 64` and steps by `4 * 64`, so a
hot expert's 64-row token blocks are dealt round-robin across four CTAs per weight slab, and its tail shrinks to about
a quarter.

## How it works

The kernel is `moe_trellis_inner_mma_prefill_mul1`, a grouped tensor-core GEMM over EXL3 trellis-coded expert weights
on the RTX 3090:

- **Grid.** `(N / 64, max_uniq, 4)`, 128 threads (4 warps). `blockIdx.x` picks 64 output rows (4 warps x 16 rows),
  `blockIdx.y` the unique expert `u` from the CSR grouping (`uniq_e`, `uniq_cnt`, `uniq_offsets`, `uniq_slots`), and
  `blockIdx.z` the token slice.
- **Early exit.** A CTA returns at once if `u >= n_uniq` or `blockIdx.z * 64 >= cnt`. An expert with at most 64 tokens
  uses only slice 0, and the other three CTAs cost only a launch slot and a few instructions.
- **Strided token loop.** Inside `trellis_n64_mma_prefill64_impl`, `m_start = blockIdx.z * 64` and
  `m_stride = gridDim.z * 64`; each iteration copies the 64 slot indices for its block into shared memory, stages the
  FP16 Hadamard-rotated activations (`s_x[2][64][16]`, 4 KB, double-buffered with 16-byte `cp.async`) and the trellis
  weight tiles (`s_tile[4][2][48]`), decodes each 16x16 weight tile once per 64 tokens (8 MMAs per `exl3_dq8`) and
  writes its `float2` outputs directly. No split-K is involved, so the z slices write disjoint rows and need no
  reduction or atomics.

The split is along tokens (M), not along K, which is why it is free of synchronization: each z slice owns whole
output rows for its token blocks.

## Why it fits the hardware and the model

The RTX 3090 has 82 SMs. For a 2,048-token chunk with top-8 routing there are 16,384 routes spread over up to 256
experts; the down projection's grid is `2048/64 = 32` CTAs wide per expert column (gate/up: `1024/64 = 16`). A hot
expert with several hundred routes gives its 16-32 CTAs many sequential 64-row blocks each, while cold experts finish
in one. Dealing those blocks across four z slices multiplies the CTAs working on the hot expert without changing the
per-CTA tile or the shared-memory footprint (about 5.75 KB per CTA), so occupancy is unchanged.

The cost of the split is re-reading and re-decoding the expert's weight tiles in each z slice that has work: four
slices on a hot expert decode its weights up to four times. That is acceptable because the hot expert's weights are
then shared by many tokens per decode (64 per block), and because the alternative is idle SMs. It would not pay if
routing were balanced and every expert had about 64 tokens, since only slice 0 would do anything.

## Results

The grid.z split shipped in the same change as the N64/M64 shared-activation tile in commit [revision omitted], so q4x has only
the combined number. From the 4,096-token prefill `nsys` breakdown (2,048-token chunks, 2x RTX 3090, Qwen4-35B-A3B,
experts split across both GPUs):

| GPU | `moe_trellis_inner_mma_prefill_mul1` before | after |
|---|---|---|
| GPU0 | 348.4 ms | 142.3 ms |
| GPU1 | 260.4 ms | 124.1 ms |

Whole-prefill wall time for 4,096 tokens went from 2.28 s (1,796 tok/s) to 1.26 s (3,244 tok/s) over the same set of
changes, which also included a new GDN prefill kernel, sparse attention and a Q8 PCIe exchange.

## Tradeoffs and pitfalls

- **Not isolated.** No A/B of `gridDim.z = 4` against 1 exists in the q4x notes; the 2.45x MoE-prefill gain belongs to
  the whole N64/M64 kernel. Measure the split alone before copying the factor of 4.
- **No threshold.** The harvest record described the split as applying only "above a count threshold". The code has no
  threshold: every expert's blocks are strided over four slices, and slices past the expert's last block exit early.
  The effective threshold is 64 rows.
- **Fixed factor.** The z count is a constant 4 rather than derived from the expert's count. A very hot expert still
  gets only 4x the CTAs; a per-expert split factor or a work queue (see the heaviest-first queue page) would balance
  further.
- **Duplicate weight decode.** Each active z slice decodes the same expert weights again. On trellis codecs, where
  decode is expensive, this is the cost to watch.
- **Grid size.** `max_uniq` is sized as `min(T * top_k, n_resident)`, so the launch carries many empty CTAs for small
  chunks; they exit at the first check.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [Heaviest-first atomic MoE work queue](<./heaviest-first-atomic-moe-work-queue.md>)
- [Last-wave tail splitting for MoE work items](<./moe-last-wave-tail-splitting.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<../gemm-gemv/exl3-trellis-mma-decode-gemv.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<./moe-expert-split-across-gpus.md>)
- [Larger prefill chunks to amortize per-chunk costs](<../prefill-batching/large-prefill-chunk-size.md>)
- [Hybrid MoE deployment recipe on 2x RTX 3090 (layer split, int8 KV window, ranked expert cache, drafting, mmap PLE table)](<../model-specific/dual-3090-hybrid-moe-deployment-recipe.md>)

<!-- END GENERATED REFERENCES -->
