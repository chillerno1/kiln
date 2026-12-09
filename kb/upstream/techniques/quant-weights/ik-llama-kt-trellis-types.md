---
id: ik-llama-kt-trellis-types
name: ik_llama.cpp KT trellis types (IQ1_KT/IQ2_KT/IQ3_KT)
category: quant-weights
secondary_categories:
  - gemm-gemv
  - cpu-kernels
summary: ik_llama.cpp's KT quant types give each group of 8 weights its own 13- or 16-bit seed and
  generate the 8 values by repeatedly multiplying the seed by 0xCBAC1FED and summing four masked
  bytes with one dp4a (or vpdpbusd / vdotq), a table-free procedural codebook at 1.75-2.125 bpw with
  an int8-activation matvec; it is the closest prior art to dsx's T16 CPU-native trellis, but codes
  groups independently instead of as a bitshift trellis.
hardware:
  - CUDA GPUs (RTX 4080 reported)
  - AVX2 / AVX-512 CPUs (Ryzen 7950X and dual Xeon 6980P reported)
  - ARM NEON (M2 Max)
hardware_features:
  - dp4a
  - _mm256_dpbusd_epi32 (AVX-VNNI)
  - vdotq_s32 (NEON)
  - 32-bit integer multiply
model_features: []
models:
  - Llama-3.1-8B-Instruct
  - Llama-2-7B
  - DeepSeek-R1-0528
bottleneck: compute
related:
  - t16-trellis-codebook
  - exl3-qtip-trellis-quant
  - trellis-int8-dot-product-gemv
  - t16-trellis-avx-vnni-fused-decode-gemv
  - cpu-trellis-decode-port-limit-analysis
  - codebook-screening-gaussian-rd-bound
  - ggml-iq-codebook-expert-kernels
  - funnelshift-trellis-state-extract
projects:
  - project: other:ik_llama.cpp
    status: default
    date: 2025-06-18
    result: IQ2_KT Llama-3.1-8B-Instruct Wiki2 PPL 10.95 vs f32 7.32; IQ3_KT mix on DeepSeek-R1-0528 PPL
      3.306 vs Unsloth UD-Q3_K_XL 3.334; IQ2_KT 8B 205.5 tok/s tg128 on RTX 4080; IQ4_KT mix 6.1
      tok/s on dual Xeon 6980P (CPU compute-bound)
lineage:
  origin: Iwan Kawrakow (ikawrakow), ik_llama.cpp, inspired by QTIP's computed trellis codebooks
    (Tseng et al.) but with no Viterbi and no Hadamard rotation. dsx did not run these types; its
    T16 literature review used them as the nearest engineering prior art.
  credit:
    - Iwan Kawrakow (ikawrakow)
    - Albert Tseng et al. (QTIP; inspiration)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11235
    - https://github.com/ikawrakow/ik_llama.cpp
    - https://github.com/ikawrakow/ik_llama.cpp/blob/main/ggml/src/ggml-cuda/template-instances/mmvq-instance-iq2_kt.cu
    - https://github.com/ikawrakow/ik_llama.cpp/pull/113
    - https://github.com/ikawrakow/ik_llama.cpp/pull/505
    - https://github.com/ikawrakow/ik_llama.cpp/pull/511
    - https://github.com/ikawrakow/ik_llama.cpp/pull/529
    - https://github.com/ikawrakow/ik_llama.cpp/pull/616
---

## What it does

The KT types are low-bit weight formats in Iwan Kawrakow's ik_llama.cpp fork. Each group of 8 weights stores one
seed, and the 8 values are computed from the seed with a few integer operations instead of being looked up in a
table. This makes the codebook effectively a procedurally generated set of 2^16 (or 2^13) 8-dimensional points, with
no memory traffic for the table and decode that maps onto the int8 dot-product instructions every target has
(`dp4a` on CUDA, `vpdpbusd` on AVX-VNNI, `vdotq_s32` on NEON). The name and the multiplier come from QTIP's
computed trellis codes, but there is no sliding bitshift trellis across a row and no Viterbi search: each group is
coded independently.

## How it works

**Storage.**

| Type | Per 8 weights | Other overhead | bpw |
|---|---|---|---:|
| IQ1_KT | 13-bit seed | scales | 1.75 |
| IQ2_KT | 16-bit seed | 4-bit scale per 32 weights, float scale per row | 2.125 |
| IQ3_KT, IQ4_KT | not detailed in our sources | | higher |

**Decode (CUDA, `mmvq-instance-iq2_kt.cu`).** For each of the 8 weights in a group:
`val *= 0xCBAC1FED`, then `dp4a(val & 0x3f3f3f3f, 0x01010101, -126)`, which sums the four 6-bit bytes of the product
and subtracts 126, giving an int8 in [-126, 126]. Four results are packed into a word and dotted with q8_1
activations by another `dp4a`. That is about 4-5 operations per weight plus a quarter `dp4a`, no table, and an
8-deep serial chain of integer multiplies per group. The codebook was changed from QTIP's 3INST specifically so that
the value comes out of the integer dot-product instructions.

**Encode.** A seed search by clustering, vectorized with AVX2 on the CPU: 2.5-4.5 minutes for an 8B model on 32
cores (dsx's estimate for its 552B model: about 3-5 CPU-hours). No Hessian-weighted Viterbi.

## Why it fits the hardware and the model

The design targets decode cost, not quantization error. On GPUs, the table-free decode avoids the shared-memory
gather that makes llama.cpp's IQ types lookup-bound, and IQ2_KT reaches about 74% of an RTX 4080's 717 GB/s at batch 1.
On CPUs it is still compute-bound: the author calls it "still somewhat slower than other quants" on AVX2, and the IQ4_KT
mix decoded at only 6.1 tok/s on a dual Xeon 6980P. The serial multiply chain is the limit, which is what dsx's T16
attacked by using a 16-bit multiply (`vpmullw` issues at twice the rate of 32-bit `vpmulld` on Alder Lake) and a
two-byte sum.

Independent per-group coding also gives up the trellis's ability to share bits between neighbouring weights, which
QTIP and EXL3 use to get closer to the rate-distortion bound at the same rate.

## Results

Reported upstream and collected by dsx's survey:

| Measurement | Result | Source |
|---|---|---|
| IQ2_KT, Llama-3.1-8B-Instruct, Wiki2 PPL | 11.00 (10.95 with this multiplier) vs f32 7.32 | PR 511 thread |
| First version, Llama-2-7B, PPL error | 28.7% vs QTIP's 33.2% | survey of PRs 113, 505, 511, 616 |
| IQ1_KT at 1.92 bpw | "nearly the same quality as IQ2_XXS at 2.13 bpw" | survey of PRs 113, 505, 511, 616 |
| IQ3_KT mix, DeepSeek-R1-0528 | PPL 3.306 vs Unsloth UD-Q3_K_XL 3.334 | PR 529 |
| IQ2_KT, Llama-3.1-8B, RTX 4080 | 205.5 tok/s tg128 | survey |
| IQ4_KT mix, dual Xeon 6980P | 6.1 tok/s decode | PR 529 |

dsx never ran the KT types on its own hardware or models.

## Tradeoffs and pitfalls

- CPU decode is compute-bound; on a RAM-bandwidth-limited desktop with CPU-resident experts, the format would decode
  slower than RAM can deliver.
- No rotation and no Hessian-weighted search, so quality per bit is behind QTIP/EXL3 at the same rate on the same
  model; it wins on encode cost (CPU minutes, not GPU hours).
- The multiplier 0xCBAC1FED is the same constant as exllamav3's `mcg` trellis codebook (q4x's trellis.cuh header);
  formats that share a multiplier are still not interchangeable, because the state definition (independent seed vs
  overlapping bitshift window) differs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [ikawrakow/ik_llama.cpp](<https://github.com/ikawrakow/ik_llama.cpp>) — [Citation 1](<https://github.com/ikawrakow/ik_llama.cpp>), [Citation 2](<https://github.com/ikawrakow/ik_llama.cpp/blob/main/ggml/src/ggml-cuda/template-instances/mmvq-instance-iq2_kt.cu>)
- [Trellis quantization](<https://github.com/ikawrakow/ik_llama.cpp/pull/113>)
- [New IQ4_KT trellis implementation](<https://github.com/ikawrakow/ik_llama.cpp/pull/505>)
- [New IQ2_KT](<https://github.com/ikawrakow/ik_llama.cpp/pull/511>)
- [New IQ2_KT, IQ3_KT and IQ4_KT, V2](<https://github.com/ikawrakow/ik_llama.cpp/pull/529>)
- [Adding IQ1_KT - 1.75 bpw SOTA quants](<https://github.com/ikawrakow/ik_llama.cpp/pull/616>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Vector-port uop counting to set the CPU trellis-decode floor](<../cpu-kernels/cpu-trellis-decode-port-limit-analysis.md>)
- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<./codebook-screening-gaussian-rd-bound.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [Trellis state extraction with one 32-bit funnel shift](<./funnelshift-trellis-state-extract.md>)

<!-- END GENERATED REFERENCES -->
