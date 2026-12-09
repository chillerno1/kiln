---
id: entropy-coded-lossless-weights
name: Entropy-coded lossless weight compression (DFloat11, Huffman, ANS, ZipServ, Unweight)
category: quant-weights
secondary_categories:
  - gemm-gemv
  - numerics
  - moe
summary: Lossless BF16 weight formats that entropy-code the exponent (about 10.5-11.3 bits per
  weight) and decode in or before the GEMM; on Hopper at small batch every public variable-length
  scheme loses to plain cuBLAS, so the Muse team kept a fixed 12-bit register-decoded code and
  parked entropy coding of NVFP4 at a +1.9-2.3% bound.
hardware:
  - H200 SXM (sm_90a) 8x NVLink
  - H100 SXM5 (Unweight numbers)
  - RTX 4090 / L40S (ZipServ numbers)
hardware_features:
  - wgmma RS (register A)
  - mma.sync m16n8k16
  - POPC
  - PRMT
  - HBM ~4.4-4.8 TB/s
model_features:
  - BF16 dense projections with exponent entropy ~2.5 bits
  - NVFP4 E2M1 codes near maximum entropy
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model) + DFlash2 drafter
bottleneck: memory bandwidth
related:
  - lossless-12bit-bf16-weight-codec
  - lossless-12bit-coded-bf16-gemv
  - lossless-bf16-in-gemm-large-m
  - nvfp4-entropy-no-repack-lever
  - lossless-6bit-nvfp4-block-scales
  - lossless-codec-exactness-gates
  - lossless-activation-compression-for-collectives
  - per-weight-instruction-budget
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: Judge weights carry 10.46 bits/weight; a Huffman exponent code reaches 10.59 (-11.9% bytes
      vs the 12.02-bit code) but needs 4+ ops/weight to decode, above the ~2-3 that beat 12 bits;
      killed. Fixed 12-bit code kept.
  - project: muse-serving
    status: rejected
    date: 2026-11-18
    result: NVFP4 entropy lane bounded at +1.9-2.3% (parked); lossless 12-bit dense priced 0.6-0.85%
      with >= 3.3 GB/GPU extra (dropped); packed12 lane -0.225% Lium / -0.0096% official on the
      final model (dropped)
lineage:
  origin: "External: DFloat11 (LeanModels; Zhang et al., arXiv 2504.11651), ZipServ (HPMLL, ASPLOS'26,
    arXiv 2603.17435), Cloudflare Unweight (cloudflareresearch, 2026), Huff-LLM (arXiv 2502.00922),
    the ANS-in-GEMM 'Shannon bound' paper (arXiv 2606.15789), ECF8, NeuZip, ZipNN. The 12-bit fixed
    code that the team kept also appears in razramon's Open Kernel Challenge submission (C12
    design). The entropy measurement, the op-budget analysis and the kill are the Muse team's."
  credit:
    - LeanModels / DFloat11 authors
    - HPMLL (ZipServ)
    - Cloudflare Research (Unweight)
    - Huff-LLM authors
    - zeyuyang8 (ECF8)
    - BorealisAI (NeuZip)
    - ZipNN
    - razramon (OKC C12 design)
    - Muse Dev B / Dev C / Research agents
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2502.00922
    - https://arxiv.org/abs/2504.11651
    - https://arxiv.org/abs/2603.17435
    - https://arxiv.org/html/2606.15789v1
    - https://arxiv.org/pdf/2605.16617
    - https://arxiv.org/pdf/2609.11356
    - https://blog.cloudflare.com/unweight-tensor-compression
    - https://github.com/BorealisAI/neuzip
    - https://github.com/HPMLL/ZipServ_ASPLOS26
    - https://github.com/LeanModels/DFloat11
    - https://github.com/cloudflareresearch/unweight-kernels
    - https://github.com/razramon/openkernelchallenge-submission/blob/main/docs/HOW_IT_WORKS.md
    - https://github.com/zeyuyang8/ecf8
    - https://github.com/zipnn/zipnn
    - https://research.cloudflare.com/papers/unweight-2026.pdf
---

## What it does

BF16 weights waste bits: the sign and 7 mantissa bits are close to incompressible, but the 8-bit exponent takes
only a handful of values per tensor, with about 2.5-2.6 bits of entropy. An entropy code (Huffman, ANS) on the
exponent brings BF16 weights to about 10.5-11 bits with no loss; a fixed-length code over a window of common
exponents with an escape for the rest gets about 11-12 bits. In a decode step bound by weight streaming, fewer
bytes should mean less time, if the decoder is cheap enough to keep up with HBM.

The Muse team (the project's Open Kernel Challenge entry on 8x H200 serving Muse Spark Open) studied all public variants and
measured its own weights. The finding: on Hopper at small batch, variable-length codes lose to plain cuBLAS because
decode costs more ALU work per weight than HBM rate allows. Only a fixed-length code decoded in registers can win,
and the team's 12-bit code was that code. Entropy coding of the NVFP4 experts had too little to gain to be worth
building.

## How it works

The public designs differ in where they decode and how:

| Scheme | Bits per BF16 weight | Decode | Fused into GEMM? | Hopper result |
|---|---|---|---|---|
| DFloat11 | 10.81-11.12 | Huffman exponent via 1-4 dependent LUT loads per weight + block prefix sum, into a per-block BF16 buffer | no; cuBLAS reads the buffer | ~2x slower than plain BF16 (survey); helps only when the model would not fit |
| Cloudflare Unweight, Huffman | ~10.9 (MLP ~68.3% of BF16) | separate decode kernel, 421-566 GiB/s on 128 CTAs | no | end to end 30-41% slower |
| Cloudflare Unweight, palette | ~12 + verbatim rows (MLP ~75.5%) | 4-bit exponent palette index + raw sign/mantissa byte; `__byte_perm` 8-entry lookups; reconstruct into smem as wgmma B | yes, but serialized (reconstruct -> barrier -> wgmma -> wait) | H100 SXM5 gate_proj 14336x4096 (Table 11), cuBLAS / exponent path / palette path: batch 1 86.1 / 109.1 / 128.1 us; batch 64 87.7 / 108.2 / 128.7; batch 256 93.8 / 149.6 / 209.9 |
| ZipServ TCA-TBE | ~11.3 (3-bit code over 7 exponents above a base, fallback BF16) | three 64-bit bitplanes per 8x8 tile, `__popcll` prefix to index packed sign/mantissa bytes, branch to fallback | yes, mma.sync m16n8k16, Flash-LLM based | wins only on GDDR: 1.31x (RTX 4090), 1.36x (L40S) avg, up to 2.21x at N = 8-32; "may not always match" cuBLAS on A100 / H800 |
| ANS inside the GEMM (arXiv [2606.15789](<https://arxiv.org/abs/2606.15789>)) | near the Shannon bound | ANS decode in the mainloop | yes | not measured by the team |
| ECF8, NeuZip, ZipNN, DietGPU / nvCOMP | ~11 | to buffer or on CPU | no | gains come from freed memory, not speed |

**The budget that decides it.** The research agent compiled ZipServ's mainloop for sm_90a and counted SASS: about
1,100 instructions per 1,024 weights regardless of N, about 21 ALU-pipe thread-ops per weight. At 64 ALU results
per clock per SM that decodes at most ~3.1 weights per clock per SM, about 0.73e12 weights/s on an H200, roughly a
quarter of its bandwidth. H200 at 4.4 TB/s delivers about 12 weights per clock per SM at 11.3 bits; an RTX 4090
needs only about 2.2, which is why ZipServ wins there. For BF16 at m = 128 on H200 (judge-like cold HBM ~3.25 TB/s,
~13.7 B per clock per SM at 1.8 GHz), BF16 is memory-bound at ~6.9 weights per clock per SM against the tensor
cores' 16; a 12-bit code lifts the HBM limit to ~9.1 (a 1.33x ceiling), an 11-bit code to ~10 (1.45x). The decode
must then stay under ~7 ALU ops per weight at 100% pipe use, and practically under ~3.

**What the team concluded would work** (and what its 12-bit codec does): a fixed-length code, no prefix sums,
decoded in registers straight into the A operand of wgmma RS (weights as M, tokens as N), with decode of k-block
k+1 overlapped with the in-flight wgmma of k-block k. That is CUTLASS's mixed-input mainloop with a 12-bit decoder in
place of the int4 dequant. Unweight's palette format is close to the team's 12-bit format, so its loss is a kernel
structure problem (weights in B via smem, no decode/MMA overlap, re-decoding B tiles across CTAs from batch ~256,
M padded to 128), not a format problem.

**The team's own measurement.** Dev C measured the challenge's generated BF16 weights at 10.46 bits per weight
(exponent 2.54 bits, sign + mantissa 7.97 incompressible); a 4-bit exponent window covers 99.993% of weights, a
3-bit window 98.6%. The team's 12-bit code stores 12.02 bits; a Huffman exponent code would reach 10.59 (-11.9%
bytes, -11.6 MB at the d1 shape). Dev B then measured, with matched loop structure, that 10.67 bits beats 12 only
if the decode adds at most ~2-3 ops per weight, while a 2-symbol shared-memory Huffman decode needs 4 or more. An
11-bit fixed code (~11.45 bits effective with escapes) was estimated at only ~+1% decode / +2.5% on the BF16 board,
and fails outright as a pure fixed code (too many exceptions).

**NVFP4 experts.** For the 4-bit routed experts the bound is worse: E2M1 codes carry 3.97 of their 4 bits, and the
E4M3 group scales at most 6% savings, so the whole lane was bounded at +1.9-2.3% and parked.

## Why it fits the hardware and the model

Lossless coding pays only where bytes, not ALU issue, set the time, and where the decoder is cheap enough per
weight. HBM GPUs deliver so many weights per clock per SM that a decoder must cost a few ops per weight; GDDR GPUs
(4090, L40S) deliver fewer and can afford ZipServ's ~21. Variable-length codes add data-dependent addressing
(prefix sums, popcounts, gathers), which costs both ALU and latency. Fixed-length codes in registers avoid both.

## Results

| Project | Conditions | Result |
|---|---|---|
| muse-kernel | challenge BF16 weights, CPU entropy measurement | 10.46 bits/weight; Huffman 10.59; current code 12.02 |
| muse-kernel | Dev B decode microbench at d1 shapes, H200 | entropy decode needs 4+ ops/weight vs ~2-3 allowed: **killed** |
| muse-kernel | Hopper hardware compression (`CU_MEM_ALLOCATION_COMP_GENERIC`) on real board weights (Dev 2, mechlab A3-DENSE-005) | granted and bit-exact, 0.994-1.010x read speed: killed |
| muse-serving | NVFP4 entropy coding | bound +1.9-2.3%: parked |
| muse-serving | lossless 12-bit dense weights for small batches | priced 0.6-0.85% with >= 3.3 GB/GPU extra if the BF16 copy stayed: dropped before implementation for space and priority |
| muse-serving | packed12 lane, final fixed model | -0.225% Lium / -0.0096% official: dropped; its CPU prerequisite (484 tensors raw-bit roundtrip exact) passed |

## Tradeoffs and pitfalls

- **Measure entropy on the weights you will serve.** The challenge's judge weights are synthetic (randn from
  reference.py's generator), so entropy had to be measured on generator output, not on real checkpoints. Real LLM
  weights are similar (DFloat11's numbers) but spread wider, which makes fixed windows need more escapes.
- **Freed memory is often the real gain.** ECF8 and DFloat11 help when the model would otherwise not fit; keeping a
  BF16 copy for prefill (as the 12-bit dense plan needed) cancels the memory win (>= 3.3 GB/GPU).
- **Below batch ~32, skip the tensor-core machinery.** Unweight's authors recommend a simple decode-and-multiply
  kernel without wgmma or TMA below about batch 32.
- **Don't put compressed weights in the smem B operand.** Unweight's serialized reconstruct-then-wgmma structure
  loses at every batch; weights belong in registers as wgmma A with decode overlapped.
- **Exact BF16 through FP8 tensor cores is not a shortcut.** Splitting a BF16 multiply into FP8 products needs many
  low-precision products per multiply (it pays only for FP32 / FP64 emulation), and FP8 accumulation is not bitwise
  reproducible (the 2026-11-01 literature pass cited arXiv [2605.16617](<https://arxiv.org/abs/2605.16617>) and "Bitwise behaviour of tensor cores",
  arXiv [2609.11356](<https://arxiv.org/abs/2609.11356>), for this).
- **Entropy is not an encoded stream.** The team's notes stress that a projected 10.59 bits excludes metadata,
  offsets, padding and escapes; the current exact streams cost 12.125-12.25 bits including padded escapes.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Huff-LLM: End-to-End Lossless Compression for Efficient LLM Inference](<https://arxiv.org/abs/2502.00922>)
- [70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)](<https://arxiv.org/abs/2504.11651>)
- [ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression](<https://arxiv.org/abs/2603.17435>)
- [Approaching Shannon Bound with Lossless LLM Weight Compression](<https://arxiv.org/html/2606.15789v1>)
- [Exceeding the Numerical and Performance Characteristics of IEEE-754 SGEMM with BFloat16 Tensor Cores on GPUs for Scientific Computing](<https://arxiv.org/pdf/2605.16617>)
- [Taming Bitwise Behavior in GPU Kernels with Tensor Core: Black-Box Reconstruction, Compiler Enforcement, and Static Verification](<https://arxiv.org/pdf/2609.11356>)
- [Unweight: how we compressed an LLM 22% without sacrificing quality](<https://blog.cloudflare.com/unweight-tensor-compression>)
- [BorealisAI/neuzip](<https://github.com/BorealisAI/neuzip>)
- [HPMLL/ZipServ_ASPLOS26](<https://github.com/HPMLL/ZipServ_ASPLOS26>)
- [LeanModels/DFloat11](<https://github.com/LeanModels/DFloat11>)
- [cloudflareresearch/unweight-kernels](<https://github.com/cloudflareresearch/unweight-kernels>)
- [razramon/openkernelchallenge-submission](<https://github.com/razramon/openkernelchallenge-submission/blob/main/docs/HOW_IT_WORKS.md>)
- [zeyuyang8/ecf8](<https://github.com/zeyuyang8/ecf8>)
- [zipnn/zipnn](<https://github.com/zipnn/zipnn>)
- [Unweight: Lossless MLP Weight Compression for LLM Inference](<https://research.cloudflare.com/papers/unweight-2026.pdf>)

## Related techniques

- [Lossless fixed-length 12-bit BF16 weight codec](<./lossless-12bit-bf16-weight-codec.md>)
- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<../gemm-gemv/lossless-12bit-coded-bf16-gemv.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<../gemm-gemv/lossless-bf16-in-gemm-large-m.md>)
- [NVFP4 expert entropy bound: no lossless repack lever](<./nvfp4-entropy-no-repack-lever.md>)
- [Lossless 6-bit NVFP4 block scales (SC6)](<./lossless-6bit-nvfp4-block-scales.md>)
- [Exactness gates for lossless weight codecs](<../methodology/lossless-codec-exactness-gates.md>)
- [Lossless BF16 activation compression for NVLink collectives (rejected)](<../multi-gpu/lossless-activation-compression-for-collectives.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)

<!-- END GENERATED REFERENCES -->
