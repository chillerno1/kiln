---
id: low-bit-format-survey-batch1-gemv
name: Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV
category: quant-weights
secondary_categories:
  - methodology
  - gemm-gemv
  - quant-calibration
summary: Rank published 1.5-2.5 bpw formats (trellis, lattice and vector codebooks, ggml IQ types,
  scalar grids) by Gaussian MSE per bit and by measured decode ops per weight against a per-pipe
  budget; trellis codes win, lookup and per-layer-table VQ formats are over the decode budget for
  hundreds of small experts, and calibration overfit turns out to be a bigger lever than any
  codebook.
hardware:
  - RTX 3090 (sm_86)
  - i7-12700K (AVX2 / AVX-VNNI)
hardware_features:
  - dp4a
  - IMAD
  - PRMT
  - SHF
  - data-dependent LDS (16 lanes/clk/SM)
  - vpgatherdd
  - vpdpbusd
model_features:
  - MoE with 384 small routed experts per layer
  - CPU and GPU expert execution
models:
  - DeepSeek-V4.1-Flash-1017 (target)
  - Llama-2-70B / Llama-3.1-70B (published results)
bottleneck: compute
related:
  - t16-trellis-codebook
  - codebook-screening-gaussian-rd-bound
  - exl3-qtip-trellis-quant
  - ik-llama-kt-trellis-types
  - ggml-iq-codebook-expert-kernels
  - gsq-rco-scalar-grid-quants
  - iq2xxs-fourth-expert-tier
  - trellis-int8-dot-product-gemv
  - smem-lut-fp4-decode
  - rco-riemannian-bit-allocation-teacher-kl
  - roofline-bytes-per-token-decode-model
  - synthetic-floor-kernel-trellis-decode
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: "Decision: keep the T16 trellis; lookup/VQ formats rejected for decode cost (dsx IQ2_XXS
      tile 42.5 us vs T16 v4 29.5 us, gate x6 on a 3090); a better codebook could cut T16's MSE by
      at most ~12% (~0.1 bit)"
lineage:
  origin: "A survey of external work: QTIP, YAQA and QuIP# (Cornell RelaxML), ExLlamaV3 (turboderp),
    Q-Palette (SNU), AQLM, VPTQ (Microsoft), GPTVQ (Qualcomm), HIGGS / FLUTE, GSQ / SLQ / RCO
    (IST-DASLab), ik_llama.cpp KT types, ggml IQ types, LLVQ. The decode cost model it is judged
    against is dsx's own (measured ISA rates on the test machine)."
  credit:
    - Tseng and De Sa et al. (QTIP, QuIP#, YAQA)
    - turboderp
    - Lee and Song (Q-Palette)
    - Egiazarian et al. (AQLM)
    - Liu et al. / Microsoft (VPTQ)
    - van Baalen et al. / Qualcomm (GPTVQ)
    - Malinovskii et al. (HIGGS)
    - Guo et al. (FLUTE)
    - Dan Alistarh's group / IST-DASLab (GSQ, SLQ, RCO)
    - ikawrakow
    - DSX Dev 3
  confidence: high
  source_urls:
    - https://arxiv.org/html/2401.06118v4
    - https://arxiv.org/html/2402.04396v2
    - https://arxiv.org/html/2402.15319v2
    - https://arxiv.org/html/2405.14852v2
    - https://arxiv.org/html/2406.11235v4
    - https://arxiv.org/html/2407.10960v4
    - https://arxiv.org/html/2409.17066v2
    - https://arxiv.org/html/2411.17525v1
    - https://arxiv.org/html/2502.02631
    - https://arxiv.org/html/2502.13179
    - https://arxiv.org/html/2503.01820
    - https://arxiv.org/html/2505.00850v2
    - https://arxiv.org/html/2505.07004v4
    - https://arxiv.org/html/2505.22988v3
    - https://arxiv.org/html/2507.07145
    - https://arxiv.org/html/2509.20214v2
    - https://arxiv.org/html/2603.11021v2
    - https://arxiv.org/html/2604.18556v2
    - https://arxiv.org/html/2605.00649v3
    - https://arxiv.org/html/2605.02404v2
    - https://arxiv.org/html/2610.14745
    - https://github.com/Cornell-RelaxML/qtip
    - https://github.com/Cornell-RelaxML/quip-sharp
    - https://github.com/IST-DASLab/GSQ
    - https://github.com/IST-DASLab/SLQ
    - https://github.com/IST-DASLab/disaggregated-quantization
    - https://github.com/Qualcomm-AI-research/gptvq
    - https://github.com/Vahe1994/AQLM
    - https://github.com/ikawrakow/ik_llama.cpp
    - https://github.com/ikawrakow/ik_llama.cpp/pull/505
    - https://github.com/inclusionAI/humming
    - https://github.com/microsoft/VPTQ
    - https://github.com/snu-mllab/Q-Palette
    - https://github.com/turboderp-org/exllamav3
    - https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50
    - https://huggingface.co/turboderp/DeepSeek-V4-Flash-0731-exl3
---

## What it does

Before writing its own expert kernels for DeepSeek-V4.1-Flash-1017 at about 2 bits, dsx surveyed every published
1.5-2.5 bpw weight format and judged each on two axes: quality per bit (mean squared error on Gaussian data at
2 bpw, against the rate-distortion bound of 0.0625) and decode cost per weight against a measured per-pipe budget on
the RTX 3090 and the i7-12700K. The survey decided the format (keep the T16 trellis), ruled out lookup-heavy and
per-layer-table codebooks for an MoE with hundreds of small expert matrices, and pointed the remaining effort at
calibration and rounding instead of the codebook.

## How it works

**The budget** (`docs/t16.md`, measured with `bench/gpu_isa.cu` and `bench/cpu_isa.c` on the test machine). Decode speed is the
larger of memory time and each pipe's instruction time. RTX 3090 rates per SM per clock: SHF / LOP3 / PRMT 64 lanes
(ALU), IMAD / IDP4A / HFMA2 64 (FMA-heavy), FFMA 128, data-dependent 4-8 byte LDS 16, 16-byte LDS 8. At ~850 GB/s
and K = 2 bits the GPU must deliver 3.4 T weights/s, so each of the ALU and FMA-heavy pipes may spend at most ~2.2 ops
per weight (1.6 at K = 1.5, 2.7 at K = 2.5). A data-dependent table lookup costs 4 ALU ops' worth of throughput, and on
a P-core a gather yields ~1.4 entries per clock, so a lookup code only pays if one lookup yields at least 4 weights.
CPU: 43 GB/s over 8 P-cores is ~4.5 weights per core clock at K = 2.

**Quality per bit**, Gaussian MSE at 2 bpw:

| Code | MSE | Source |
|---|---:|---|
| Rate-distortion bound | 0.0625 | |
| Trellis: QTIP 1MAD / 3INST / HYB, EXL3 mul1, Q-Palette TCQ | 0.068-0.071 | QTIP Table 1, simulation |
| T16 (dsx) | 0.071 in the survey table (0.0665 in dsx's own Viterbi benchmark) | `bench/cbq.c` |
| Leech lattice (LLVQ) | 0.078 | arXiv [2603.11021](<https://arxiv.org/abs/2603.11021>) |
| E8 lattice (QuIP# E8P; IQ2_XXS uses an E8-derived grid) | 0.089 | QTIP Table 1 |
| 2-D VQ (HIGGS, Q-Palette VQ) | 0.107-0.109 | Q-Palette code, simulation |
| Scalar 2-bit grids (GSQ's {-2,-1,0,1}, ParetoQ) | 0.119-0.149 | simulation |

Trellis codes sit 9-14% above the bound, and no format found does better at 2 bits.

**Decode cost against the budget:**

- **Lookup codes** (E8P, the llama.cpp IQ types, ik_llama.cpp's IQ2_KT at 4-5 ops per weight) are over budget. Measured
  on the 3090 with nsys medians, 6 experts gate x6: dsx IQ2_XXS tile 42.5-42.7 us, IQ1_S 41.0, IQ2_XS 50.2-50.4,
  IQ2_S 51.7-51.8, against T16 v4 29.3 us at K = 1.5 and 29.5 at K = 2.
- **Per-layer 1 MiB tables** (AQLM 1x16, VPTQ) do not fit hundreds of small expert matrices: the table is amortized
  over too few weights and is L2-gather bound.
- **Scalar grids** decode in ~0.5-1 op per weight and could reach the DRAM floor (~21 us for gate x6 at K = 2, about
  30% under T16 v4), but cost 1.7-2.1x T16's error at the same bits. GSQ recovers that with Gumbel-softmax training
  (Kimi-K2.5 took 24 h on 8 x H200), outside a $0 budget.
- **GPTVQ 4D** (8-bit index -> 4 int8 weights from a 1 KiB table) feeds dp4a directly and has a fixed 0.125-0.25 bpv
  table overhead per group regardless of matrix size (`bpv = log2(k)/d + k*d*b_c/l`), so small experts do not inflate
  it; its GPU kernels were unreleased. VPTQ reaches ~2 bpw near QuIP# / AQLM quality (Llama-2-70B 2.07 bpw, Wiki2 3.93
  vs FP16 3.12) but its encoder is expensive: the agent estimated ~340 GPU-hours for the first k-means at this
  model's size.
- **Closest published kernel:** exllamav3's int8 GEMV for mul1 (one IMUL and one dp4a per weight), which its comments
  measure 29% faster than its fp16 GEMV at K = 2 on a 3090.

T16 v4 spends 1.66 ALU + 1.72 FMA-heavy ops per weight, under the K = 2 budget, and its GPU GEMV beats every IQ type
of Unsloth's UD-IQ1_M mix at every K measured.

## Why it fits the hardware and the model

At batch 1 every expert GEMV streams its weights once, so the format must decode at memory speed on both the GPU
(~2 ops per weight) and the CPU (~4.5 weights per core clock). Formats that need data-dependent shared-memory reads
pay 4x on the GPU's LDS path and very little on bandwidth, and MoE models multiply table overheads by the expert
count. The published batch-1 numbers confirm the decode bound: QTIP reaches about 29% of a 3090's bandwidth and
IQ2_XXS about 47%. A survey of this shape transfers to any batch-1 engine: compute each format's ops per weight from
its SASS or source, compare to bytes-per-weight divided by bandwidth, and only then compare quality.

## Results

The survey's decision for dsx: the format stays T16, and the remaining gains are in how the quantizer uses data.

| Remaining lever | What the survey found |
|---|---|
| Rounding | YAQA (Kronecker-factored Hessians of the full-model KL) reports ~30% lower KL at 2 bits on Llama-3.1-70B-Instruct (0.497 -> 0.335), but for 40 x 384 experts its FP32 factors would take several TB, and exllamav3's collector skips fused MoE experts |
| Bit allocation | RCO (exact-budget allocator from the GSQ group) and Q-Palette's ILP pick a width per tensor; dsx v2's tier selection by output error per byte already did this (KL 0.462 -> 0.395) |
| Calibration coverage | dsx's trellis experts lose 1.6-2.4x from calibration to eval tokens, UD's 1.0-1.2x; this gap is larger than any codebook difference |
| Codebook | at most ~12% MSE over T16, about 0.1 bit |

Selected published numbers the subagent collected (as reported by the papers, not re-measured): QTIP HYB 2 KiB table,
Llama-2-70B on a 3090 15.3 tok/s; AQLM 2x8 on a 3090, 70B 14.3 tok/s; GuidedQuant + LNQ 2.01 bpw with 64 B half2 pair
tables per row, Llama-2-70B 31.6 tok/s on a 3090 (about 58% of peak, the fastest 3090 70B figure found); EXL3 mul1 on
DeepSeek-V4-Flash KL 0.211 at 2.04 bpw; GPTVQ 2D 3.125 bpv on Snapdragon X Elite 26.15 tok/s vs llama.cpp Q4_0 17.95.
SLQ and RCO turned out to be allocators over INT2-INT8, not sub-3-bit formats. The report also covered formats that did not change the decision: SAGE (8 sign bits, a 6-bit
direction index into a 1 KiB shared table and a 4-bit radius per 8 weights, 2.25-2.5 bpw; Qwen3-4B at batch 1 on a
4090 265.2 vs QTIP 167.3 tok/s), CCQ from Baidu (table-free convolutional codes at 2.06 bpw; DeepSeek-V3-0324 average
87.76 vs 90.01 at 8 bits), ICQuant (top 5% of each row as outliers with their own 2-bit k-means grids, 2.3 bpw; a 4090
matvec 23.3 vs QTIP 32.9 us), ParetoQ (QAT, 2-bit grid with Gaussian MSE 0.1188, ~30B training tokens), PTQ1.61 (20% of
input channels at 4 bits, the rest binarized, 1.61 bpw, no kernel) and ternary grids (llama.cpp TQ1_0 / TQ2_0 at
1.6875 / 2.0625 bpw, Gaussian MSE 0.190). ggml's IQ tables are 1-8 KiB (IQ2_XXS 2 KiB, IQ2_XS 4 KiB, IQ2_S 8 KiB), and
a 4096 x 14336 IQ2_XXS matvec on a 3090 takes 34.07 us, about 47% of peak bandwidth.

## Tradeoffs and pitfalls

- **MSE on Gaussian data is a proxy.** Real rotated expert weights are close to Gaussian after Hadamard, but the
  real-weight error and the calibration transfer gap must still be measured per format.
- **Two T16 MSE numbers exist** (0.071 in the survey table, 0.0665 in the Viterbi benchmark that also puts EXL3 mul1 at
  0.0640); compare formats only within one measurement.
- **Power caps distort GEMV timings.** dsx-serve.sh's 230 W cap throttles a 3090 within about a second of
  back-to-back GEMVs (44 -> 65 us); time each config in its own process with pauses.
- **Names can be wrong.** the project's "RSO" matched no published method; the nearest were RCO and RSQ ("Rotate, Scale,
  then Quantize", [arXiv 2503.01820](https://arxiv.org/html/2503.01820), a GPTQ token-weighting variant).
- Survey numbers are dated (October 2026); `docs/t16.md` says so explicitly.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Extreme Compression of Large Language Models via Additive Quantization](<https://arxiv.org/html/2401.06118v4>)
- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/html/2402.04396v2>)
- [GPTVQ: The Blessing of Dimensionality for LLM Quantization](<https://arxiv.org/html/2402.15319v2>)
- [PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression](<https://arxiv.org/html/2405.14852v2>)
- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/html/2406.11235v4>)
- [Fast Matrix Multiplications for Lookup Table-Quantized LLMs](<https://arxiv.org/html/2407.10960v4>)
- [VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models](<https://arxiv.org/html/2409.17066v2>)
- [Pushing the Limits of Large Language Model Quantization via the Linearity Theorem](<https://arxiv.org/html/2411.17525v1>)
- [ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization](<https://arxiv.org/html/2502.02631>)
- [PTQ1.61: Push the Real Limit of Extremely Low-Bit Post-Training Quantization Methods for Large Language Models](<https://arxiv.org/html/2502.13179>)
- [RSQ: Learning from Important Tokens Leads to Better Quantized LLMs](<https://arxiv.org/html/2503.01820>)
- [ICQuant: Index Coding enables Low-bit LLM Quantization](<https://arxiv.org/html/2505.00850v2>)
- [GuidedQuant: Large Language Model Quantization via Exploiting End Loss Guidance](<https://arxiv.org/html/2505.07004v4>)
- [Model-Preserving Adaptive Rounding](<https://arxiv.org/html/2505.22988v3>)
- [CCQ: Convolutional Code for Extreme Low-bit Quantization in LLMs](<https://arxiv.org/html/2507.07145>)
- [Q-Palette: Fractional-Bit Quantizers Toward Optimal Bit Allocation for Efficient LLM Deployment](<https://arxiv.org/html/2509.20214v2>)
- [Leech Lattice Vector Quantization for Efficient LLM Compression](<https://arxiv.org/html/2603.11021v2>)
- [GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling](<https://arxiv.org/html/2604.18556v2>)
- [Model Compression with Exact Budget Constraints via Riemannian Manifolds](<https://arxiv.org/html/2605.00649v3>)
- [Statistically-Lossless Quantization of Large Language Models](<https://arxiv.org/html/2605.02404v2>)
- [SAGE: Pushing 2-Bit Vector-Quantized LLMs toward Real-World Usability](<https://arxiv.org/html/2610.14745>)
- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip>)
- [Cornell-RelaxML/quip-sharp](<https://github.com/Cornell-RelaxML/quip-sharp>)
- [IST-DASLab/GSQ](<https://github.com/IST-DASLab/GSQ>)
- [IST-DASLab/SLQ](<https://github.com/IST-DASLab/SLQ>)
- [IST-DASLab/disaggregated-quantization](<https://github.com/IST-DASLab/disaggregated-quantization>)
- [Qualcomm-AI-research/gptvq](<https://github.com/Qualcomm-AI-research/gptvq>)
- [Vahe1994/AQLM](<https://github.com/Vahe1994/AQLM>)
- [ikawrakow/ik_llama.cpp](<https://github.com/ikawrakow/ik_llama.cpp>)
- [New IQ4_KT trellis implementation](<https://github.com/ikawrakow/ik_llama.cpp/pull/505>)
- [vllm-project/humming](<https://github.com/inclusionAI/humming>)
- [microsoft/VPTQ](<https://github.com/microsoft/VPTQ>)
- [snu-mllab/Q-Palette](<https://github.com/snu-mllab/Q-Palette>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>) — [Citation 1](<https://github.com/turboderp-org/exllamav3>), [Citation 2](<https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50>)
- [turboderp/DeepSeek-V4-Flash-0731-exl3](<https://huggingface.co/turboderp/DeepSeek-V4-Flash-0731-exl3>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<./codebook-screening-gaussian-rd-bound.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [ik_llama.cpp KT trellis types (IQ1_KT/IQ2_KT/IQ3_KT)](<./ik-llama-kt-trellis-types.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [GSQ-RCO scalar-grid IQ1_M quants](<./gsq-rco-scalar-grid-quants.md>)
- [IQ2_XXS as a fourth per-expert allocator tier (codebook GPTQ)](<./iq2xxs-fourth-expert-tier.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<./smem-lut-fp4-decode.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<../quant-calibration/rco-riemannian-bit-allocation-teacher-kl.md>)
- [Bytes-per-token roofline model of decode speed](<../methodology/roofline-bytes-per-token-decode-model.md>)
- [Synthetic lower-bound kernel for trellis decode cost on AVX-VNNI](<../methodology/synthetic-floor-kernel-trellis-decode.md>)

<!-- END GENERATED REFERENCES -->
