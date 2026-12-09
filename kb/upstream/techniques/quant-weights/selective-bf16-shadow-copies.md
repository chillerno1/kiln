---
id: selective-bf16-shadow-copies
name: Selective BF16 shadow copies of quantized weights for large batches
category: quant-weights
secondary_categories:
  - gemm-gemv
  - offload-memory
  - prefill-batching
summary: Keep a dense BF16 copy next to the quantized weights (all of them when HBM allows, or only
  the projections where it measured worth it) and route few-row products to the quantized kernel and
  larger ones to BF16 BLAS; on big-memory AMD accelerators it buys prefill and batch throughput for
  the memory the copies take.
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - large HBM capacity
  - hipBLASLt BF16 GEMM
  - MFMA i8 16x16x32
model_features:
  - MLA-style attention projections wq_b / wo_a / wo_b
  - MoE experts at MXFP4 and 3-bit codebook
  - GGUF Q4_K/Q6_K
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: VRAM capacity
related:
  - tiled-gguf-mma-layout
  - hotness-split-native-mxfp4-cold-requant
  - cublaslt-hard-to-beat-dense-bf16-m128
  - lossless-bf16-in-gemm-large-m
  - hipblaslt-tuning-override-table
  - amd-wvsplitk-gemv-decode-lessons
  - multi-precision-expert-pool-manifest
  - tensor-core-prefill-dense-projections
projects:
  - project: dsx
    status: default
    date: 2026-10-24
    result: "BF16 copies of wq_b, wo_a, wo_b only (~9.4 GB of the 15.2 GB full set); no copies: prefill
      3,680 -> 2,741 tok/s; MI325X"
  - project: pocket-engine
    status: default
    date: 2026-10-15
    result: "9B Q4_K_M on MI325X: 81 tok/s (dequant to scratch per product) -> 215 tok/s at 1 request,
      3,914 at 64; earlier int8 MFMA tiles took 27/284/316 -> 76/528/814 tok/s at 1/16/64
      (superseded)"
lineage:
  origin: Original to the project's projects; neither the dsx AMD experiments nor the pocket-engine
    commits cite an outside source. Keeping a dequantized dense copy for compute-bound shapes is a
    common serving pattern, but no specific external origin appears in our sources.
  credit:
    - project contributors (dsx AMD six-hour session, E18/E20)
    - project contributors (pocket-engine sessions)
  confidence: medium
  source_urls: []
---

## What it does

Quantized weights save memory and win at small batch, where the product is a bandwidth-bound GEMV. At larger row
counts (prefill chunks, many concurrent requests, wide speculative verify) the product becomes compute-bound, and a
vendor BF16 GEMM on a plain dense matrix is faster than any dequant-fused kernel. On an accelerator with spare HBM
the cheapest way to get both is to keep a second, dense BF16 copy of some or all weights and pick the path by row
count. The design question is which matrices deserve a copy, since every gigabyte of copies is memory taken from
something else (here, expert precision).

## How it works

**Path choice by rows.** The product checks the number of rows. Below a threshold it runs the quantized kernel on
the packed weights; above it, BF16 BLAS on the shadow copy. dsx's AMD runner used a BF16 BLAS threshold of 32 rows;
raising it to 128 measured flat (184.44 -> 188.16 aggregate tok/s at B8 K5) and was rejected. pocket-engine measured
16 rows as the crossover on MI325X for GGUF (at 256 rows: 109 us for dequant-to-bf16 + hipBLASLt vs 288 us for the
int8 MFMA tiles).

**Selective copies (dsx, MI325X, DeepSeek-V4.1-Flash).** dsx's AMD runner (`build_bdense`) originally duplicated
every FP8 dense matrix in BF16, 15.2 GB in total. E20 added opt-in substring filters to `build_bdense` (default:
copy everything), with the existing FP8/custom path as fallback for matrices without a copy. The kept profile
copies only the attention projections `wq_b`, `wo_a` and `wo_b`, about 9.4 GB, which cover most dense FLOPs. A
skip-head variant (dropping the ~1.3 GB head copy, which ordinary prefill does not use) was also on the test list.
The freed memory goes back to the expert budget. The agentic profile reserves 8.0 GB for a native four-bit MTP draft
and 16.0 GB for other serving buffers inside a 24 GB target-placement budget, and places 3,378 MXFP4 and 11,982 CB3
experts.

**Copy everything when it fits (pocket-engine, MI325X, GGUF).** pocket-engine first gave its tiled GGUF int8 path
(qtile8) a native gfx942 MFMA 16x16x32 int8 version (110462b): a lane's 8 inputs of a weight row at one step are one
nibble word of the tiled layout, which unmasks to the byte order `quant_act8` already stores activations in, so both
operands are plain loads, and Q6_K takes two products per step (one per 16-input scale) as on NVIDIA. bench-linear
then showed dequant-to-bf16 for hipBLASLt winning from 16 rows (0684cec), and after the merge into main (029c77f)
every GGUF product on AMD first dequantized its weights to bf16 scratch, even for one row. Commit [revision omitted] dequantizes once at load into a bf16 copy (`Part::dense`)
that every product reads, but only when that leaves a quarter of the GPU's memory free. `POCKET_GGUF_DENSE=0` turns
it off. The values are the same as the dequantized GGUF, so outputs are identical.

## Why it fits the hardware and the model

The MI325X has 256 GiB of HBM, so a 9B or 27B GGUF model plus a full bf16 copy is small, and spending memory to skip
dequant is a good trade. For DeepSeek-V4.1-Flash the HBM is full: the experts alone nearly fill it, and every
gigabyte of BF16 copies demotes about that many gigabytes of experts from native MXFP4 to the 3-bit codebook (CB3).
That is why dsx copies only the three attention projections. In this MLA-style model they dominate dense prefill
FLOPs, so a few matrices recover most of the prefill gain.

On a consumer card (24-32 GB) none of this applies: the quantized format is there to make the model fit at all.

## Results

**dsx, MI325X (EXPERIMENTS.md E18, E20, and the entry headed 02:43, evening of 2026-10-24 Pacific).**

| Profile | Expert placement | KL vs teacher | Prefill / throughput |
|---|---|---:|---|
| reserve 24, full BF16 copies (baseline) | 3,378 MXFP4 / 11,982 CB3 | 0.0761 | 3,680 input tok/s |
| reserve 20, full copies | more native MXFP4 | 0.0698 | flat |
| reserve 8, no copies | more native MXFP4 | 0.0574 | 2,741 input tok/s |
| higher native FP4, no copies | 5,186 MXFP4 / 10,174 CB3 (243.8 GB) | | B4 replays 377.90 / 360.17 aggregate tok/s, TTFT 6.83 / 6.74 s |
| baseline placement with top-3 BF16 copies | 3,378 / 11,982 | | ~365-424 aggregate tok/s, TTFT ~5.3-5.9 s |

The higher-FP4 placement was rejected: no clear decode gain for the prefill loss. The selective three-projection
profile was kept. A later plan (E22) keeps only those three copies to free 5.8 GB for a native-FP4 draft and records
the prefill penalty as "previously ~13%"; the comparison it refers to is not spelled out there.

**pocket-engine, MI325X, Qwen3.5-9B Q4_K_M.**

| Path (commit) | Tok/s by concurrent requests |
|---|---|
| original GGUF path on AMD (before 110462b) | 27 / 284 / 316 at 1 / 16 / 64 |
| int8 MFMA 16x16x32 tiles for every batch (110462b) | 76 / 528 / 814 at 1 / 16 / 64; 210 of 220 picks match Transformers |
| int8 below 16 rows, dequant to bf16 + hipBLASLt above (0684cec) | 90 / 589 / 908 / 1,450 / 2,119 at 1 / 8 / 16 / 32 / 64 |
| dequant to bf16 scratch for every product, every batch (after merge 029c77f) | 81 at 1 request (bf16 model: 225) |
| dense bf16 copy read by every product ([revision omitted], default) | 215 at 1 request, 3,914 at 64 |

## Tradeoffs and pitfalls

- Copies give up the memory savings of quantization; they make sense only on large-memory accelerators, and on a
  full card they cost expert precision. In dsx the tradeoff is KL against prefill speed.
- the project's decision rule for the dsx profiles (2026-10-24, 17:11 Pacific): the four-shape task gauntlet decides; KL and numerical
  checks are diagnostic only, and a modest prefill slowdown is acceptable if it buys decode or task throughput.
- Mixing paths by row count can break consistency. In pocket-engine, int8 tiles below 16 rows and bf16 above broke
  the prefix-cache consistency test, because the prefix cache splits the same prompt into differently sized runs
  that then took different kernels. After the merge into main (029c77f), GGUF on AMD dequantizes to bf16 for every
  batch so differently split runs stay consistent, and the dense copy made that free.
- pocket-engine enables the copy only if a quarter of the GPU's memory stays free afterwards; without that guard the
  copy would take KV cache space.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<./tiled-gguf-mma-layout.md>)
- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<./hotness-split-native-mxfp4-cold-requant.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<../gemm-gemv/cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<../gemm-gemv/lossless-bf16-in-gemm-large-m.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<../gemm-gemv/hipblaslt-tuning-override-table.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<../gemm-gemv/amd-wvsplitk-gemv-decode-lessons.md>)
- [Multi-precision expert pool with a per-deployment manifest](<../quant-calibration/multi-precision-expert-pool-manifest.md>)
- [Tensor-core GEMMs (INT8 or bf16) for prefill dense projections](<../gemm-gemv/tensor-core-prefill-dense-projections.md>)

<!-- END GENERATED REFERENCES -->
