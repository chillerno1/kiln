---
id: fp32-precision-sensitive-intermediates
name: Keeping precision-sensitive intermediates in FP32 in a BF16 engine
category: numerics
secondary_categories:
  - model-specific
  - linear-attention-ssm
  - attention-kernels
summary: In an otherwise BF16 engine, keep a short list of intermediates in FP32 (SiLU(gate)*up
  rounded once, the residual sum that feeds RMSNorm, attention scores and softmax sums, the Gated
  DeltaNet recurrent state, and sparse-attention indexer scores) so outputs match the published
  reference and long-context top-k selection does not degrade.
hardware:
  - RTX 5090 (sm_120)
  - RTX 3090 (sm_86)
  - any CUDA GPU
hardware_features:
  - FP32 accumulation and registers
model_features:
  - SwiGLU
  - pre-norm residual
  - (1+w) Gemma-style RMSNorm
  - Gated DeltaNet recurrent state
  - lightning indexer top-512 selection over FP4 Q/K
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - gdn-state-half-precision-storage-fp32-math
  - emulate-reference-precision-without-native-format
  - sparse-indexer-topk-selection
  - teacher-forced-reference-accuracy
  - deterministic-multiblock-argmax-lowest-index
  - match-reference-rounding-points
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: F32 mode 512/512 teacher-forced picks vs Transformers (max log-prob error 0.0000259); BF16
      507/512 vs vLLM, BF16 mean log-prob error 0.01254 vs vLLM's 0.01484 against the F32 reference
      (RTX 5090, 16 chats x 32 tokens)
  - project: dsx
    status: default
    date: 2026-10-17
    result: indexer scores in f32 (the reference computes them in bf16, where ties are common); avoids
      the past-200K context loss reported for another engine's f16 indexer; no KL difference
      measurable at 1K-token evals
lineage:
  origin: "switchyard: original, validated against the published Qwen3.5 Transformers implementation
    and vLLM at the project's direction. dsx indexer: prompted by ik_llama.cpp issue #2683, where
    ikawrakow suspected an f16 indexer for V4.1 losing context past ~200K."
  credit:
    - the project team (direction)
    - Codex (switchyard native engine)
    - Claude (dsx sessions)
    - "ikawrakow (ik_llama.cpp issue #2683)"
  confidence: high
  source_urls:
    - https://github.com/ikawrakow/ik_llama.cpp/issues/2683
    - https://huggingface.co/Qwen/Qwen3.5-0.8B
    - https://huggingface.co/docs/transformers/model_doc/qwen3_5
---

## What it does

Running a model in BF16 does not mean every intermediate should be BF16. A few values are either rounded twice
where the reference rounds once, accumulated over many steps, or compared against each other to make discrete
choices. Rounding those to BF16 (7 mantissa bits) moves the engine away from the reference by more than the BF16
weights themselves do. The technique is to identify that short list and keep it in FP32 while everything else
(weights, KV, GEMM inputs) stays BF16 or lower.

## How it works

The switchyard native engine (Rust on Candle, serving Qwen3.5) keeps these in FP32:

- **SwiGLU product.** `silu(gate) * up` is computed in FP32 and rounded once to the model dtype. Rounding
  `silu(gate)` to BF16 and then multiplying would round twice.
- **Residual sum before the norm.** The RMSNorm reads the FP32 sum of the two residual streams; only the retained
  residual is rounded. A BF16 regression case distinguishes normalizing before and after residual rounding.
- **Norm weights.** Qwen3.5's Gemma-style `(1 + w)` RMSNorm weights are pre-added once at load, then the fused
  F32 norm kernel runs.
- **Full attention.** Scores and softmax accumulation are FP32; the value product uses rounded unnormalized
  exponentials and divides by the FP32 denominator afterward.
- **Gated DeltaNet state.** The recurrent state stays FP32 across steps.

dsx (DeepSeek V4.1) keeps the sparse-attention indexer in FP32. `indexer_score` computes
`score[t][s] = sum_h relu(q[t][h] . k[s]) * w[t][h]` with `q` in FP32 (fake-FP4 rounded), `k` stored as BF16, and the
dot products and head sum in FP32, one warp per key position (128 dims, 4 per lane, 32 heads). The top-512 of these
scores picks which compressed KV blocks each query attends to.

## Why it fits the hardware and the model

These values cost little to keep in FP32: they live in registers or are a single vector per token, so precision
costs almost no bandwidth. The model properties decide which ones matter. SwiGLU and pre-norm residuals appear in
every layer, so a systematic extra rounding accumulates. A delta-rule recurrent state integrates every token since
the start of the sequence, so BF16 rounding error grows with context. The indexer's top-512 is a ranking: at long
context many scores are close, BF16 scores tie often, and a tie broken differently selects different KV blocks.
That is the mechanism behind the ik_llama.cpp report that V4.1 lost context past about 200K tokens, which ikawrakow
attributed to an f16 indexer.

## Results

**switchyard (RTX 5090, 16 synthetic chats, 32 output tokens, context 128, EOS ignored):**

| Comparison | Result |
|---|---:|
| F32 teacher-forced picks vs Transformers 5.17.0 | 512 / 512 |
| F32 max expected-token log-prob error | 0.000025894 |
| F32 complete sequences, single and batched | 16 / 16 each |
| BF16 teacher-forced picks vs vLLM 0.31.0 | 507 / 512 |
| BF16 complete sequences vs vLLM, single / batched | 11 / 16, 11 / 16 |
| BF16 mean log-prob error vs the F32 reference | 0.01254 (vLLM BF16: 0.01484) |
| BF16 max log-prob error vs the F32 reference | 0.39704 (vLLM BF16: 0.27758) |

The five BF16 pick differences all had reference top-two margins between 0 and 0.25. vLLM itself produced
different single vs batched sequences on five cases.

**dsx:** the engine-floor audit rated indexer precision a "small" difference at the 1,024-token eval length, since
in layers 2-19 at most 512 positions are reachable (the top-512 takes all of them) and only layers 20-39 past
position 512 make real choices. The FP32 choice is aimed at long context; no long-context A/B is recorded.

## Tradeoffs and pitfalls

- FP32 GDN state doubles recurrent state memory versus BF16 or FP16 storage. q4x chose FP16 storage with FP32 math
  instead; see [gdn-state-half-precision-storage-fp32-math](../linear-attention-ssm/gdn-state-half-precision-storage-fp32-math.md).
- Matching the reference in F32 does not prove bitwise equivalence between BF16 kernels; switchyard's BF16 gate is
  reported without a passing tolerance, and strict BF16 sequence parity with vLLM still fails.
- A lower mean error than vLLM on one corpus does not establish better quality.
- The reference may itself compute something in lower precision (DeepSeek's indexer is BF16). Choosing FP32 there
  makes the engine deviate from the reference on purpose; teacher-KL at short context will not show the benefit.
- Tie-breaking matters as much as precision for discrete choices: switchyard's greedy sampler picks the lowest id on
  equal logits, matching PyTorch, because Candle's CUDA argmax could keep a higher id from a lower lane.
- The switchyard corpus validates implementation behavior, not long-context accuracy.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Bug: DeepSeek v4.1 Flash suddenly loses track of context at long context sizes (i.e. amnesia)](<https://github.com/ikawrakow/ik_llama.cpp/issues/2683>)
- [Qwen/Qwen3.5-0.8B](<https://huggingface.co/Qwen/Qwen3.5-0.8B>)
- [Qwen3.5 · Hugging Face](<https://huggingface.co/docs/transformers/model_doc/qwen3_5>)

## Related techniques

- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<../linear-attention-ssm/gdn-state-half-precision-storage-fp32-math.md>)
- [Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format](<./emulate-reference-precision-without-native-format.md>)
- [GPU top-k selection for the sparse-attention indexer](<../attention-kernels/sparse-indexer-topk-selection.md>)
- [Teacher-forced accuracy against a reference implementation](<../methodology/teacher-forced-reference-accuracy.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<../sampling/deterministic-multiblock-argmax-lowest-index.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)

<!-- END GENERATED REFERENCES -->
