---
id: ggml-iq-codebook-expert-kernels
name: ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels
category: quant-weights
secondary_categories:
  - cpu-kernels
  - gemm-gemv
  - moe
  - low-level-gpu
summary: Run llama.cpp's 8-weight codebook formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S) natively
  as routed-expert types in a custom engine, with SIMD CPU dot products, GPU decode tiles that keep
  the grid tables in shared memory, and one-thread-per-group f16 expansion for prefill; the formats
  beat scalar 2-bit grids per byte but decode is gather- and instruction-bound on both CPU and GPU.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120; dev box)
  - i7-12700K AVX2 / AVX-VNNI
  - 128 GB DDR4-3200
hardware_features:
  - shared-memory codebook tables
  - L1/L2-resident grids
  - __byte_perm (PRMT)
  - vpshufb byte shuffles
  - dp4a
model_features:
  - MoE 384 routed experts + 1 shared per layer top-6
  - expert matrices 2304x5120 / 5120x2304
  - CPU-resident cold experts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - ggml-kquant-iquant-cpu-expert-kernels
  - iq1s-delta-shift-fold-activation-sums
  - gptq-error-feedback-on-iq-codebooks
  - iq2xxs-fourth-expert-tier
  - hybrid-gguf-mixed-tensor-recipes
  - byte-permute-register-lut-decode
  - codebook-screening-gaussian-rd-bound
  - t16-trellis-codebook
  - gsq-rco-scalar-grid-quants
  - hadamard-128-expert-rotation
  - q6k-q5k-plane-reorder-gemv
  - dequant-then-cublas-prefill
projects:
  - project: dsx
    status: superseded
    date: 2026-10-21
    result: dsx-ud (Unsloth UD-IQ1_M experts + dsx dense) KL 0.270 at 142 GB; CPU 28-39 GB/s on 16
      threads; GPU tiles 1.6-2.5x Q2_0's time (IQ1_S 38 us vs Q2_0 28 us per 6 experts on 3090);
      superseded by T16 (KL 0.196 at 141 GB)
  - project: other:llama.cpp
    status: default
    date: 2026-10-21
    result: "Upstream reference: ~450-550 GB/s batch-1 IQ matvec on a 3090; CPU IQ kernels 14-20 GB/s on
      14 cores of the i7-12700K"
lineage:
  origin: "The IQ formats are Iwan Kawrakow's (ikawrakow) in llama.cpp/ggml: 8-weight vectors coded as
    indices into grids derived from the E8 lattice idea in QuIP#. Unsloth's dynamic GGUFs (UD-IQ1_M,
    UD-IQ1_S) made them the strongest public 1-2 bit DeepSeek-V4.1 quants. dsx's CPU kernels, GPU
    tiles, shared-memory staging and prefill expansion are original to dsx."
  credit:
    - ikawrakow (IQ formats)
    - Georgi Gerganov and ggml contributors
    - Unsloth (Daniel Han; UD quants)
    - Cornell RelaxML (QuIP# E8P)
    - dsx agents (DSX Dev 3 / V2 sessions)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2402.04396
    - https://arxiv.org/abs/2406.11235
    - https://arxiv.org/abs/2407.10960
    - https://github.com/ggerganov/llama.cpp/pull/6302
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/ggml-org/llama.cpp/pull/30517
    - https://github.com/ggml-org/llama.cpp/pull/4773
    - https://github.com/ggml-org/llama.cpp/pull/5999
    - https://github.com/ikawrakow/ik_llama.cpp
    - https://github.com/ikawrakow/ik_llama.cpp/pull/529
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
    - https://unsloth.ai/blog/deepseekr1-dynamic
---

## What it does

llama.cpp's IQ formats quantize 8 weights at a time by storing an index into a fixed grid of 8-dimensional
points, plus signs and small per-group scales. At 1.5-2.5 bits per weight this gets much closer to the
rate-distortion limit than any scalar grid (ternary, Q2_0, Q2_K), because joint coding of 8 near-Gaussian values
wastes fewer bits than coding each one alone. In October 2026 Unsloth's UD-IQ1_M / UD-IQ1_S GGUFs of
DeepSeek-V4.1-Flash-1017 were the best public 1-2 bit builds, and they beat dsx's scalar 2-bit build on quality at a
smaller size.

dsx implemented these formats as native routed-expert types so it could serve Unsloth's experts as shipped (the
"dsx-ud" build: Unsloth's UD-IQ1_M experts with dsx's own dense weights) on 2x RTX 3090 + i7-12700K, with experts
split between GPU VRAM and host RAM. The work produced the formats' runtime costs on both decoders, which in turn
motivated the T16 trellis that replaced them.

## How it works

**The formats.** All are QK_K = 256-weight superblocks with an fp16 superblock scale.

- **IQ1_S** stores ternary 8-vectors from a 2,048-entry subset of the 3^8 points, so an index costs 11 bits per 8
  weights (1.375 bits per weight instead of log2(3) = 1.585). Each 32 weights add a 3-bit scale and an asymmetric
  +-1/8 shift ("delta"), which reshapes the grid toward a Gaussian. Most of IQ1_S's edge over plain ternary comes from
  that scale and shift.
- **IQ1_M** uses the same 2,048-entry grid but packs the scales and offsets differently: per-16 scales and a shift per
  8-weight group (see [gsq-rco-scalar-grid-quants](<./gsq-rco-scalar-grid-quants.md>) for its exact layout).
- **IQ2_XXS / IQ2_XS / IQ2_S** use 256-, 512- and 1,024-entry grids of 8-vectors with sign bits. All three grids use
  only three magnitudes (8, 25, 43 in grid units).
- The IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ1_S blocks are 66, 74, 82, 98, 110 and 50 bytes, none a
  multiple of 4 (IQ1_M at 56 bytes and IQ4_XS at 136 bytes are).

**CPU kernels.** dsx's SIMD dot products read the compressed rows directly against int8 activations (q8_K-style:
256 int8 values, one float scale, 16 int16 block sums). AVX2 applies the grid signs to the activations rather than
the weights. For IQ2_XS / IQ2_S, the per-16 scale vector is built from one byte shuffle per 32 weights, once per block,
instead of two broadcasts and an insert (~5% in cache, b42a86a). IQ1_S's +-1/8 shift is folded into one `madd` per
256 weights against per-16 activation sums (its own page: [iq1s-delta-shift-fold-activation-sums](<../cpu-kernels/iq1s-delta-shift-fold-activation-sums.md>)).

**GPU decode tiles.** Each tile decodes 8-weight groups for the 6 routed experts of a token and does the dot product
in registers. The grid tables live in dynamic shared memory; copying them in 16 bytes per thread (01a1157 / 39afd22)
cut the fill cost. IQ1_S moved to llama.cpp's packed 4-bit grid, which halves its table to 8 KB (257b12c / a3fc1b5).
GPU-resident IQ1_S, IQ2_XS and IQ2_S are repacked at load into aligned layouts (aa00346).

**Prefill expansion (`dequant_f16_iq8`, 3f42d90).** Prefill expands expert weights to f16 for tensor-core GEMMs. One
thread per 8-weight group decodes the group's scale, grid entry and signs once and does one 16-byte store. The old
path used one thread per weight and, for repacked types, rebuilt the whole GGUF block per weight.

**Proposed but not built (kernel survey, 2026-10-21).**

- IQ1_S: store the grid pre-scaled (bytes -8/0/8, or packed nibbles) so the table load is used directly, and apply the
  delta once per 32-weight block as `sgn * (2s + 1) * sum_x(block)` with `sum_x` computed once per token. That removes
  about 7 ALU ops per 4 weights from `tile_iq1s` (estimated 46 -> 30-35 us per tile call). ggml's
  `vec_dot_iq1_s_q8_1` already uses `ds.y` (d * sum) for the delta and an 8 KB u32 table of unsigned nibbles that
  needs only 2 mask ops per 8 weights (ik_llama.cpp's CPU `mul_mat_iq1_s_q8_2_x4` uses the same trick); llama.cpp PR 30517 puts 2 rows in a block to share
  q8 loads and claims 1.27x on a 3090.
- IQ2: because the grids have three magnitudes, each 8-weight entry fits a u32 of 2-bit codes decoded by one
  `__byte_perm` per 4 weights against a signed lookup. The tables then become small enough to replicate per lane, which
  removes shared-memory bank conflicts (QTIP keeps 32 table copies and FLUTE tunes duplicates for the same reason; FLUTE claims 2-4x).
  Estimated 10-30% on IQ2 GEMVs; check ncu bank-conflict counters first.

## Why it fits the hardware and the model

The formats fit the model: after Hadamard-style incoherence the weights are near Gaussian, and joint 8-D coding
closes much of the gap to the rate-distortion bound that scalar grids leave at 1-2 bits (QuIP#'s E8 lattice, then
QTIP/EXL3 trellises, take the same path further). The tables (2-16 KB) fit L1 or shared memory.

They fit the decoders poorly. Each 8-weight group needs a table gather, and on the GPU shared-memory lookups run
at 16 lanes per clock, so the tiles are lookup-bound rather than bandwidth-bound. On the CPU the decode takes about 35
instructions per 32 weights in both dsx's and ggml's implementations; IQ2_XXS reaches about 6 GB/s per core against
8.5 for dsx's ternary PTQ1_0, so about 8 cores are needed to keep up with RAM (upstream llama.cpp per core: IQ2_XXS
5.2 GB/s, IQ1_S 4.1, Q3_K 15.0, Q8_0 42.5). Because dsx runs most experts on the
CPU at RAM bandwidth, a format that is 2x slower to decode slows those experts about 2x. Large-codebook formats (AQLM,
VPTQ, GPTVQ) were ruled out for the CPU on the same grounds, and shared-basis experts (MoBE) were ruled out too.

The same research pass explained why Unsloth won. llama.cpp's importance matrix is the diagonal of GPTQ's Hessian
without error compensation, so dsx's GPTQ scoring was already ahead on calibration; the gap came from the format.
For a Gaussian source the best 3-level scalar quantizer (Lloyd-Max) has MSE 0.190 at 1.58 bits against a
rate-distortion bound of about 0.11, so ternary sits about 2.4 dB above the bound. The pass also flagged that dsx's
per-expert Hessians are probably rank-deficient: 160 x 2,048 calibration tokens x 6 / 384 experts is about 5.1K
tokens per expert, below K = 5,120 for gate/up.

llama.cpp's own CUDA matvec (MMVQ, `vecdotq.cuh`) reaches about 450-550 GB/s at batch 1 on a 3090. The format
survey traced this to two things: the IQ grids are static `__device__` arrays read through L1/L2 rather than staged
in shared memory, and the non-4-byte-aligned blocks force 32-bit words to be assembled from 16-bit loads
(`get_int_b2`).

## Results

| Measurement | Result | Conditions |
|---|---|---|
| Quality, Unsloth UD-IQ1_S vs dsx v3a scalar | KL 0.361 at 122 GB vs 0.397 at 148 GB | Lucebox 1017 eval, 8 x 1024 tokens vs FP8 top-256 |
| dsx-ud build (UD-IQ1_M experts + dsx 8-bit dense + FP8 Engram) | KL 0.270, top-1 79.0% at 142 GB | same eval |
| Unsloth UD-IQ1_M file run as shipped | dsx KL 0.277 / top-1 78.0% / PPL 10.11; llama.cpp on the same file 0.275 / 78.8% / 10.11 | same eval |
| Unsloth UD-IQ1_M as shipped, speed on the test machine | dsx decode 28.8 tok/s, prefill 261 tok/s at 3,000 tokens; llama.cpp decodes it at about 12 tok/s | 2x RTX 3090 + i7-12700K |
| CPU IQ kernels, dsx | 28-39 GB/s on 16 threads | i7-12700K, 128 GB DDR4 |
| CPU IQ kernels, llama.cpp | 14-20 GB/s on 14 cores | same host, vs ~40 GB/s RAM |
| GPU tile, IQ1_S vs Q2_0 | 38 us vs 28 us per 6 experts | RTX 3090 |
| GPU tiles at first build (aa00346) | IQ2_XXS 41 us, IQ1_S 46, IQ2_XS 54, IQ2_S 60-70 vs Q2_0 28 | RTX 3090, 6 experts' gate rows, T <= 8 |
| IQ2 table copy, 16 B per thread (gate x6) | IQ2_XXS 47 -> 40 us, IQ2_XS 51 -> 43, IQ2_S 65 -> 49 | RTX 3090 |
| IQ1_S on packed 4-bit grid (8 KB table) | 46 -> 38 us | RTX 3090 (5090: 19 -> 18 us) |
| Prefill expansion per 2304 x 5120 matrix | 0.9-1.6 ms -> 50-78 us (GGUF blocks 90-130 -> 46-107 us) | identical output |
| Prefill, UD-IQ1_M as-is | 3,000 tokens 10.5 -> 7.68 s (285 -> 390 tok/s); 50 tokens 2.81 -> 1.55 s | 2x RTX 3090, A-B-B-A |
| As-is Unsloth decode, V2 session | 27.1 -> 29.9 tok/s, mostly grouped o_a (126 -> 73 us/layer); fair A/B with all Q6_K changes 20.31 -> 22.99 tok/s, KL bit-identical 0.277178 | 2x RTX 3090, adaptation off |
| GPTQ error feedback onto IQ grids (one layer) | IQ1_M 12% lower error than ternary at 1.75 bits; IQ2_XXS beats Q2_0 with 8% fewer bits | held-out expert outputs |

Unsloth's UD-IQ1_S experts average about 1.70 bits per weight (dsx's scalar build: 2.03), chosen per whole tensor,
with more bits for late-layer `down_proj` (IQ1_S in layers 0-19, IQ2_XXS in 20-39; Unsloth's R1 recipe had
protected the early `down_proj` layers instead), about 115 GB over 543.5B expert parameters. Its attention is Q6_K
(layers 0-26) and Q5_K (27-39), shared experts Q8_0 or Q6_K. Unsloth's dense weights are smaller than dsx's, which
left room on GPU0 for about 1,720 experts against 1,050. For comparison, ik_llama.cpp's trellis IQ3_KT mix scored
PPL 3.306 on DeepSeek-R1-0528 against Unsloth UD-Q3_K_XL's 3.334 (ik_llama.cpp PR 529), but its IQ4_KT mix decoded
at only 6.1 tok/s on a dual Xeon 6980P. The IQ path was superseded when dsx's T16 trellis reached KL 0.196 at
141 GB with CPU decode at RAM speed.

## Tradeoffs and pitfalls

- GPU tile time was roughly decode work plus memory reads with little overlap; register caps and more warps per tile
  did not help.
- 5090 gains did not predict 3090 gains (IQ1_S 19 -> 18 us on the 5090 against 46 -> 38 us on the 3090). Measure on
  the target GPU.
- An expert's format must suit where it runs. dsx's adaptive cache moves experts between CPU and GPU, so a format that
  is fine on one side and slow on the other costs either way.
- Gate and up of an expert must share a format in dsx's expert store.
- Raw (unrepacked) GGUF blocks on the GPU cost far more in prefill than repacked ones; repack at load.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)
- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [Fast Matrix Multiplications for Lookup Table-Quantized LLMs](<https://arxiv.org/abs/2407.10960>)
- [IQ1_M: 1.75 bpw quantization](<https://github.com/ggerganov/llama.cpp/pull/6302>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [CUDA: faster MMVQ for low-bit types](<https://github.com/ggml-org/llama.cpp/pull/30517>)
- [SOTA 2-bit quants](<https://github.com/ggml-org/llama.cpp/pull/4773>)
- [1.5 bit: we can do even better](<https://github.com/ggml-org/llama.cpp/pull/5999>)
- [ikawrakow/ik_llama.cpp](<https://github.com/ikawrakow/ik_llama.cpp>)
- [New IQ2_KT, IQ3_KT and IQ4_KT, V2](<https://github.com/ikawrakow/ik_llama.cpp/pull/529>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)
- [Run DeepSeek-R1 Dynamic 1.58-bit](<https://unsloth.ai/blog/deepseekr1-dynamic>)

## Related techniques

- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<../cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md>)
- [IQ1_S CPU decode: fold the +-1/8 shift into one madd per block via activation sums](<../cpu-kernels/iq1s-delta-shift-fold-activation-sums.md>)
- [GPTQ error feedback onto llama.cpp IQ codebooks](<../quant-calibration/gptq-error-feedback-on-iq-codebooks.md>)
- [IQ2_XXS as a fourth per-expert allocator tier (codebook GPTQ)](<./iq2xxs-fourth-expert-tier.md>)
- [Mixed per-tensor GGUF recipes (another publisher's low-bit experts + own high-precision dense)](<../quant-calibration/hybrid-gguf-mixed-tensor-recipes.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<./codebook-screening-gaussian-rd-bound.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [GSQ-RCO scalar-grid IQ1_M quants](<./gsq-rco-scalar-grid-quants.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<../gemm-gemv/q6k-q5k-plane-reorder-gemv.md>)
- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<../gemm-gemv/dequant-then-cublas-prefill.md>)

<!-- END GENERATED REFERENCES -->
