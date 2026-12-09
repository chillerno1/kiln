---
id: gsq-rco-scalar-grid-quants
name: GSQ-RCO scalar-grid IQ1_M quants
category: quant-weights
secondary_categories:
  - cpu-kernels
  - gemm-gemv
  - quant-calibration
summary: IST-DASLab's GSQ (Gumbel-Softmax quantization of GGUF grid assignments and scales) with RCO
  bit allocation publishes standard-format GGUFs (IQ1_M / IQ2_XXS / IQ2_XS / IQ3_XXS); dsx served
  the DeepSeek-V4.1 release natively through new IQ1_M kernels and found it weaker than its own T16
  trellis, and q4x and qfnx judged it weaker per bit than Hadamard + trellis and below the <3-bit
  quality cliff.
hardware:
  - 2x RTX 3090 (sm_86) + i7-12700K AVX-VNNI / AVX2 (the test machine box)
hardware_features:
  - int8 mma.sync k16 for independently scaled 16-weight groups
  - AVX-VNNI vpdpbusd unsigned x signed dots
  - AVX2 byte-pair dots
model_features:
  - MoE routed experts
  - Engram hash constants (I64 token map; primes; 64-bit multipliers)
  - shared sibling Engram GGUF
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: quality
related:
  - ggml-iq-codebook-expert-kernels
  - t16-trellis-codebook
  - rco-riemannian-bit-allocation-teacher-kl
  - requant-from-published-lowbit-double-rounding
  - exl3-qtip-trellis-quant
  - hadamard-128-expert-rotation
  - unsigned-offset-vnni-signed-codebook
  - vnni-int8-dot-runtime-isa-dispatch
  - int8-mma-small-batch-verify-gemm
  - teacher-logit-kl-quality-gate
projects:
  - project: dsx
    status: experimental
    date: 2026-10-26
    result: GSQ-RCO served at 17-19.75 tok/s decode, 410.8 tok/s prefill (1,341 tokens) on 2x3090; PPL
      10.387 / top-1 76.59% / KL 0.323 vs T16's 9.542 / 80.94% on 8,184 held-out tokens
  - project: q4x
    status: rejected
    date: 2026-12-06
    result: Strata + GSQ-RCO-IQ3_XXS (14 GB, 1x3090) decoded fresh code at 298 tok/s vs q4x v0.1.5 at
      337-346 tok/s (2x3090, 5.2 bpw trellis); not adopted
  - project: qfnx
    status: rejected
    date: 2026-12-08
    result: "Kept experts at 4.0-4.25 bpw + RAM offload: 133.9 tok/s median decode with MTP-4
      speculation vs decodrs' reported 104 tok/s raw (no draft) with 2-bit GSQ-RCO Q2_0 on 2x3090;
      not a like-for-like comparison"
lineage:
  origin: GSQ (Gumbel-Softmax Quantization; Dadgarnia ... Alistarh, IST-DASLab, arXiv 2604.18556) and
    RCO (Helcig & Alistarh, IST-DASLab, arXiv 2605.00649). The IQ1_M container is ikawrakow's ggml
    format. dsx's IQ1_M kernels were written by a Codex session; the q4x/qfnx analyses are the
    project's agent teams.
  credit:
    - IST-DASLab (Dan Alistarh's group; GSQ and RCO)
    - ISTA-DASLab Hugging Face releases
    - ikawrakow (IQ1_M)
    - "@superalesha (alesha-pro Strata fork, Qwen4 GSQ-RCO)"
    - "@TeksEdge and lingster (decodrs)"
    - Codex session (dsx IQ1_M support)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2604.18556
    - https://arxiv.org/abs/2605.00649
    - https://github.com/IST-DASLab/GSQ
    - https://github.com/IST-DASLab/RCO
    - https://github.com/alesha-pro/Strata
    - https://github.com/ggerganov/llama.cpp/pull/6302
    - https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
    - https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
    - https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF
    - https://huggingface.co/models
    - https://raw.githubusercontent.com/lingster/decodrs/main/README.md
    - https://x.com/TeksEdge/status/2130316482756436119
    - https://x.com/superalesha/status/2129549226761671163
---

## What it does

GSQ keeps standard GGUF formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ3_XXS, Q2_0) but replaces llama.cpp's greedy grid
assignment: it relaxes each group's choice of grid point with a Gumbel-Softmax and jointly optimizes the
assignments and group scales by gradient descent. RCO then allocates bit widths per tensor under an exact size
budget. Because the output is ordinary GGUF, any engine with the right kernels can serve it, and the releases spread
quickly through the consumer-GPU engine scene (Strata forks, decodrs). The cost is compute at quantization time
(the GSQ paper reports 24 hours on 8 x H200 for Kimi-K2.5).

Three of the project's projects met it. dsx implemented its IQ1_M type and served the DeepSeek-V4.1 GSQ-RCO release next to
its own T16 build. q4x evaluated the Qwen4-35B GSQ-RCO GGUFs as an alternative to its trellis experts. qfnx decided
against any sub-3-bit expert quant, citing GSQ-RCO users' coding regressions and q4x's own RCO postmortem.

## How it works

**The DeepSeek release.** ISTA-DASLab's DeepSeek-V4.1-Flash-1017 GSQ-RCO build is labelled IQ2_XXS (2.00 bpw,
248.8 GB) but mixes IQ1_M, IQ2_XS and IQ2_XXS expert tensors, one type per layer, with a shared sibling Engram GGUF
(`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`) named by the metadata key `deepseek41.engram.file`.

**IQ1_M layout (GGML type 29).** 256 weights in 56 bytes: 32 low-index bytes, 16 high-index/shift bytes and 8
packed-scale bytes; the block's fp16 scale is spread over the high nibbles of four scale words. Each group of 8
weights selects an entry of the IQ1_S 2,048-entry grid and its own +-1/8 offset; each group of 16 has an odd
integer scale.

**dsx CPU kernel.** Reads compressed rows directly and forms exact signed bytes `8 * grid +- 1` (magnitudes up to
135), applies the per-16 scale, and uses VNNI unsigned-magnitude x signed-activation dot products against dsx's
per-256 int8 activations. The AVX2 fallback applies scales after its byte-pair dot products, because pre-scaled
values would saturate the i16 intermediate sums.

**dsx GPU store and kernel.** The GPU copy keeps the 56-byte footprint but separates an aligned 48-byte code body
from an 8-byte scale tail. Decode reconstructs int8 operands in registers and uses k16 integer tensor-core
instructions so each independently scaled 16-weight group is one MMA step; one weight read serves up to 8 token
vectors. Prefill expands raw or repacked blocks 8 weights at a time into the f16 GEMM path. IQ1_M requires the fast
GPU store (`DSX_OLD_MOE=1` is rejected).

**Loader.** Accepts I64 tensors for the Engram hash constants (token map, primes, multipliers) and preserves the
64-bit multiplier bit patterns; recognizes the release's `engram_q`, `engram_k`, `engram_wkv` names. The release
does not embed dsx's tokenizer JSON, so `--tokenizer` is passed explicitly.

**Validation.** `core/tests/iq1m.rs` checks every decoded weight against an independently generated llama.cpp
oracle covering all 2,048 grid indices, both shift signs, and zero, subnormal, normal and signed fp16 scales.

## Why it fits the hardware and the model

GSQ improves the rounding inside a fixed scalar or small-codebook grid, so it inherits the grids' limits: at 2-3
bits per weight a scalar grid stays far from what joint coding (EXL3/QTIP trellises, T16) reaches on rotated,
near-Gaussian weights. The q4x analysis concluded it is weaker per bit than trellis + Hadamard-128 + per-expert
Hessians. On sm_86 the IQ formats also decode slower than the `mul1` trellis because of table lookups and many small
scale groups; in Strata on one 3090, a 19 GB UD-IQ4_XS decoded faster than the 14 GB GSQ-RCO-IQ3_XXS. IQ1_M's GPU kernel
in dsx is slower than its IQ2_XXS kernel because every 16-weight group has its own scale.

## Results

**dsx, DeepSeek-V4.1-Flash-1017 on the test machine (2x RTX 3090 + i7-12700K, 123 GiB RAM), 2026-10-26.**

| Measurement | Result |
|---|---|
| Held-out quality, 8,184 tokens vs FP8 teacher | GSQ-RCO PPL 10.387, top-1 76.59%, top-256 KL 0.323; dsx T16 PPL 9.542, top-1 80.94% |
| Decode, greedy smoke requests | 17.02 and 19.75 tok/s (T16 on the same box: about 35 tok/s) |
| Prefill, 1,341-token prompt, no cache | 3.264 s (410.8 tok/s) |
| Six IQ1_M gate matrices (15.5 MB), 3090 | 49 us; six down matrices 46 us, plus 2-3 us activation quantization |
| CPU, six full experts (46.5 MB), 16 threads | 1.97 ms (23.6 GB/s), below RAM bandwidth |
| Placement with a 100 GB arena | 1,547 experts on GPU0, 2,719 on GPU1, 11,620 copies in RAM, 1,021 left in mapped files |
| GSQ -> T16 requantization pilot (six experts) | +23.5% expert-output error over GSQ alone with T16's allocation, +15.8% at 2.5-bit T16 |

The conclusion was to make T16 from the original checkpoint rather than from GSQ's already-quantized weights (see
[requant-from-published-lowbit-double-rounding](<../quant-calibration/requant-from-published-lowbit-double-rounding.md>)). No full GSQ-to-T16 model was built.

**q4x, Qwen4-35B-A3B (2026-12-06).** GSQ-RCO-IQ3_XXS (3.25 bpw, 14.03 GB, fits one 3090) reported 99.6% BF16
recovery and beat Unsloth UD-Q4_K_XL on Strata's perplexity (8.369 vs 8.538). In speed, Strata with GSQ-RCO-IQ3_XXS on
one 3090 decoded fresh code at 298 tok/s against q4x v0.1.5's 337-346 tok/s on 2x3090 at 5.2 bpw trellis. Not adopted.

**qfnx, Qwen3.8-Flash-Next (2026-12-08).** decodrs fits the whole model in 48 GB of VRAM on 2x3090 with 2-bit
GSQ-RCO Q2_0 and reports 104.2 / 102.5 / 102.8 tok/s raw (no draft). qfnx kept 4.0-4.25 bpw Hadamard-128 trellis
experts (4.17 bpw average) with RAM offload and reached 133.9 tok/s median decode (README, with native MTP-4 speculative decoding and a
128K q8 KV cache), so the two numbers differ in drafting as well as in quantization.

## Tradeoffs and pitfalls

- dsx's comparison used an eval corpus that had also been used for T16 tuning, so it is preliminary rather than
  blind.
- q4x's own RCO-style bit allocation over trellis tiles (branch `exp/gsq-rco-quant`) beat its baseline on teacher KL
  (0.1236 vs 0.1298 All-6) but regressed live agentic coding in 7 consecutive runs; teacher-forced KL did not catch it
  ([rco-riemannian-bit-allocation-teacher-kl](<../quant-calibration/rco-riemannian-bit-allocation-teacher-kl.md>), docs/RCO_POSTMORTEM.md). qfnx treats that and the 2-bit coding-loop
  reports as a "<3-bit cliff".
- Gate and up of an expert must share a format in dsx's expert store; the release satisfies this.
- An existing dsx routing-rank file can seed expert placement, but it was not calibrated on this quantization.
- Requantizing a published low-bit quant stacks a second rounding error on the first.
- The early dsx pipeline once labelled "GSQ" was really GPTQ (the Gumbel-Softmax refinement was never implemented);
  the Codex session corrected that history. It also noted that an "RCO-lite" allocator driven by local
  output-error estimates had preceded T16 in dsx; neither was IST-DASLab's GSQ or RCO.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling](<https://arxiv.org/abs/2604.18556>)
- [Model Compression with Exact Budget Constraints via Riemannian Manifolds](<https://arxiv.org/abs/2605.00649>)
- [IST-DASLab/GSQ](<https://github.com/IST-DASLab/GSQ>)
- [IST-DASLab/RCO](<https://github.com/IST-DASLab/RCO>)
- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [IQ1_M: 1.75 bpw quantization](<https://github.com/ggerganov/llama.cpp/pull/6302>)
- [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](<https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF>)
- [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](<https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>)
- [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](<https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF>)
- [Models – Hugging Face](<https://huggingface.co/models>)
- [lingster/decodrs](<https://raw.githubusercontent.com/lingster/decodrs/main/README.md>)
- [Post by @TeksEdge](<https://x.com/TeksEdge/status/2130316482756436119>)
- [Post by @superalesha](<https://x.com/superalesha/status/2129549226761671163>)

## Related techniques

- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<../quant-calibration/rco-riemannian-bit-allocation-teacher-kl.md>)
- [Requantizing a published low-bit quant (double rounding) - rejected](<../quant-calibration/requant-from-published-lowbit-double-rounding.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [Unsigned-offset weights for VNNI on signed codebooks, with an activation block-sum correction](<../cpu-kernels/unsigned-offset-vnni-signed-codebook.md>)
- [VNNI int8-dot CPU expert kernels with runtime ISA dispatch and per-format activation layout](<../cpu-kernels/vnni-int8-dot-runtime-isa-dispatch.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)

<!-- END GENERATED REFERENCES -->
