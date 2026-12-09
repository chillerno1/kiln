---
id: batch-invariance-score-test
name: Batching tests compare log-probs alone vs in a batch
category: methodology
secondary_categories:
  - numerics
summary: Because GEMM kernels are chosen by batch size and differ in the last bit, test continuous
  batching by scoring the same teacher-forced tokens alone and among other requests and comparing
  picks and log-probabilities within a tolerance (with near ties allowed), not by requiring
  identical greedy text.
hardware:
  - any CUDA GPU
hardware_features: []
model_features: []
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: quality
related:
  - teacher-forced-reference-accuracy
  - batch-invariant-gemm-numerics
  - deterministic-fixed-order-reductions
  - golden-reference-kernel-parity-gates
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: replaced the flaky greedy-text equality test; bf16 holds picks to near ties (TIE_GAP 0.126)
      with median |dlogprob| < 0.01; FP8/FP4 activations or FP8 KV take 90% pick agreement and
      median < 0.03
lineage:
  origin: Original to pocket-engine (project contributors sessions); the commit and transcript cite no
    outside source. The underlying fact, that batch-size-dependent kernel choice breaks bitwise
    batch invariance, is widely known in the inference community.
  credit:
    - the project team
    - Claude (pocket-engine sessions)
  confidence: high
  source_urls: []
---

## What it does

A continuous-batching engine must not change a request's predictions because other requests share its steps. The
naive test, generate greedily alone and in a batch and assert the texts are equal, fails spuriously: the engine picks
GEMM kernels (split-K, tile shapes, cuBLAS algorithms) by the number of rows in the step, so the same row's dot
products are summed in a different order and differ in the last bit. At a near tie between the top two tokens that
last bit flips the greedy pick, and from then on the two texts diverge entirely even though nothing is wrong.

pocket-engine (the project's Rust + CUDA Qwen3.5 server) replaced that test with a score comparison. The same prompt and the
same forced continuation are scored teacher-forced, once alone and once among the other fixture requests, and the
per-position picks and log-probabilities are compared with the same tolerance machinery the engine uses against the
Hugging Face Transformers reference.

## How it works

The test is `batching_does_not_change_predictions` in `tests/gpu.rs`:

1. Build the engine with the prefix cache off (`prefix_cache: Some(0)`). With it on, the first prompt's cached prefix
   would move its remaining tokens into a step shared with the others, so "alone" and "together" would not compare the
   same computation.
2. Load the model's fixture pairs (`tests/fixtures/<size>.pairs.json`: prompt token ids plus forced continuation ids).
3. `alone = e.score(items(&pairs[..1]))`, `together = e.score(items(&pairs))`. Scoring runs each prompt as prefill and
   each forced token as a decode step, so both paths are exercised. Keep the argmax and the top-k log-probs per
   position.
4. Compare `alone` with `together[..1]`:
   - bf16 modes: `agree()` asserts that every pick matches unless the alone run's top two are within `TIE_GAP = 0.126`
     (one bf16 step of log-probability), and that the median `|lp_together(argmax_alone) - lp_alone(top1)|` is under
     0.01.
   - FP8 or FP4 activations, or an FP8 KV cache: `close_enough(.., 90, 0.03)`, at least 90% of picks equal and the
     median log-prob difference under 0.03. These formats round activations (or cached K/V) coarsely enough to magnify
     the last-bit batch differences about as much as their own error against bf16, so they take the quantized bar.
5. Still run greedy generation for all prompts together for 8 tokens and assert each output is non-empty, so the
   generate path is smoke-tested without a text-equality assertion.

The same commit moved the FP8 KV cache onto the FP8 accuracy bar in the Transformers comparison
(`fp8() || kv_fp8()` -> 93% agreement, median < 0.03), for the same reason.

## Why it fits the hardware and the model

Any engine that selects kernels by M (rows per step) has this property: cuBLAS heuristics, split-K counts chosen from
the SM count and workspace, tensor-core tile shapes. Making the engine bitwise batch-invariant is possible (fixed
shapes, pinned algorithms, fixed-order reductions; see [batch-invariant-gemm-numerics](<../numerics/batch-invariant-gemm-numerics.md>)) but costs speed. A score-based
test lets the engine keep its fast batch-dependent kernels while still catching real batching bugs, such as rows
reading another sequence's KV, wrong positions or mis-sized masks, which show up as large log-prob differences or
picks that disagree away from ties.

## Results

No speed effect; the result is a stable test suite. The previous form of the test asserted `alone[0] == together[0]`
on 24 greedy tokens and had already been special-cased for FP8/FP4/KV-FP8 to compare scores; [revision omitted] made score
comparison the rule in every mode, because GEMM kernels differ by batch size in the last bit in every mode, not only
in the quantized ones.

## Tradeoffs and pitfalls

- Greedy text equality is the wrong invariant for batching. One flipped near tie makes the rest of the text unrelated,
  so the failure says nothing about how wrong the engine is.
- Disable the prefix cache for this test, or the "alone" request is no longer computed the way it would be alone.
- The tie allowance must be in units of the format's resolution. 0.126 is one bf16 step of log-probability; a looser
  gap hides bugs and a tighter one brings the flakiness back.
- Quantized modes need their own bar. FP8 activations and FP8 KV magnify batch-order rounding to roughly their own
  error level, so they cannot be held to the bf16 bar.
- A median bound plus a pick-agreement bound catches both systematic drift (median moves) and isolated wrong rows
  (picks disagree far from ties).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)

<!-- END GENERATED REFERENCES -->
