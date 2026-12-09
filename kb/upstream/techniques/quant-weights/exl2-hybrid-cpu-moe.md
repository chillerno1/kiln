---
id: exl2-hybrid-cpu-moe
name: EXL2 as format for hybrid CPU-RAM MoE (rejected)
category: quant-weights
secondary_categories:
  - moe
  - offload-memory
summary: "dsx evaluated ExLlamaV2 / EXL2 for DeepSeek-V4.1-Flash on 2x RTX 3090 + 128 GB RAM and
  rejected it without building anything: the engine needs every weight in VRAM and has no V4.1
  support, and as a format EXL2's GPTQ rounding with mixed bits per layer is a coarser version of
  what dsx already did per expert, moving the same bytes at the same bits per weight."
hardware:
  - 2x RTX 3090 (sm_86)
  - i7-12700K
  - 128 GB DDR4-3200 (the test machine)
hardware_features: []
model_features:
  - MoE with 138 GB of routed experts against 48 GB VRAM
  - experts in host RAM
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - exl3-qtip-trellis-quant
  - per-expert-scalar-quant-tiers
  - cross-layer-expert-tier-allocation-error-per-byte
  - ggml-kquant-iquant-cpu-expert-kernels
projects:
  - project: dsx
    status: rejected
    date: 2026-10-18
    result: No gain expected; not built
lineage:
  origin: EXL2 is turboderp's ExLlamaV2 format. The rejection analysis is dsx's.
  credit:
    - turboderp (ExLlamaV2)
  confidence: medium
  source_urls:
    - https://github.com/turboderp-org/exllamav2
---

## What it does

This entry records a negative result. EXL2 (ExLlamaV2's format) quantizes each layer with GPTQ-style error feedback
and mixes bit widths per layer, chosen by measured error, to hit any average between about 2 and 8 bits per weight.
dsx checked whether it would help DeepSeek-V4.1-Flash-1017 on the project's the test machine box (two RTX 3090s with 48 GB of VRAM, an
i7-12700K and 128 GB of DDR4), where most routed experts live in host RAM and run on the CPU.

## How it works

The analysis took three questions, each answered no:

- **As an engine.** ExLlamaV2 needs every weight in VRAM. dsx's experts were 138 GB against 48 GB of VRAM, ExLlamaV2
  has no CPU or RAM tier for experts, and it does not support the V4.1 architecture. It cannot run the model on this
  box at all.
- **As a quant format.** EXL2 is GPTQ rounding with mixed bits per layer. dsx already did the same more finely: GPTQ
  per expert, across three tiers, weighted by calibration traffic. At equal bits per weight it moves the same bytes,
  so it decodes at the same speed with roughly the same quality.
- **Against where the time goes.** Decode time was bytes per token: about 14 ms of dense weights on GPU0, already
  streaming near bandwidth, and 15-25 ms of RAM experts on the CPU, capped by DDR4 at about 40 GB/s. EXL2 changes
  neither.

## Why it fits the hardware and the model

It does not fit: hybrid CPU-GPU MoE serving needs a format with a fast CPU kernel and an engine that splits experts
across RAM and VRAM. EXL2 is a GPU-only format with GPU-only kernels.

## Results

None measured. Nothing was built.

## Tradeoffs and pitfalls

- A format that only changes how bits are allocated, at the same bits per weight, cannot speed up a byte-bound
  decode. It can only change quality per byte, and dsx's per-expert allocation already went further.
- The same FINDINGS entry flagged EXL3 (QTIP trellis codes) differently: better quality per bit for GPU-resident
  experts, but likely compute-bound on the CPU. That was later confirmed by measurement (see [exl3-qtip-trellis-quant](<./exl3-qtip-trellis-quant.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [turboderp-org/exllamav2](<https://github.com/turboderp-org/exllamav2>)

## Related techniques

- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<../quant-calibration/cross-layer-expert-tier-allocation-error-per-byte.md>)
- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<../cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md>)

<!-- END GENERATED REFERENCES -->
