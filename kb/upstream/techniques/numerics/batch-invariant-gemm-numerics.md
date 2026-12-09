---
id: batch-invariant-gemm-numerics
name: Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)
category: numerics
secondary_categories:
  - methodology
  - gemm-gemv
summary: Make prefill, decode and batched execution produce the same logits for a request regardless
  of what else shares the step, by fixing the GEMM M shape so cuBLASLt always picks the same kernel;
  where that is impractical (FP8 serving), test batching with score tolerances instead of
  greedy-text equality.
hardware:
  - RTX 5090 (sm_120)
  - H100 (sm_90a)
hardware_features:
  - cuBLASLt algorithm heuristics
  - FP8 E4M3 tensor cores
model_features: []
models:
  - Nanbeige4.3-33B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: quality
related:
  - batch-invariance-score-test
  - exact-spec-batch-invariant-verify
  - deterministic-fixed-order-reductions
  - pad-m-to-dodge-cublas-cliff
  - cublaslt-offline-algorithm-search
  - teacher-forced-reference-accuracy
projects:
  - project: other:nanbeige
    status: superseded
    date: 2026-10-25
    result: "fixed 32-row GEMM shape: bit-identical final logits over all 166,912 vocab entries, batched
      vs sequential, for a 25-token and a 250-token multi-chunk prompt (RTX 5090)"
  - project: pocket-engine
    status: rejected
    date: 2026-10-12
    result: pinning one cuBLASLt FP8 algorithm per matrix (POCKET_FP8_PIN=64/256) did not make
      Qwen3.5-2B FP8 batch-invariant on RTX 5090; reverted; FP8 batching test now requires 90% pick
      agreement and median log-prob difference < 0.03
lineage:
  origin: original to these projects (both observed algorithm-dependent drift in their own equivalence
    tests). The general idea that batch-size-dependent reduction order is the main source of LLM
    serving nondeterminism was popularized by Thinking Machines Lab's 2025 post 'Defeating
    Nondeterminism in LLM Inference'; it is not cited in our sources.
  credit:
    - the project team
    - Codex agent (Nanbeige session)
    - Claude (pocket-engine sessions)
    - Thinking Machines Lab (general idea)
  confidence: medium
  source_urls: []
---

## What it does

A GEMM library picks a kernel per problem shape. cuBLASLt's heuristic gives a different algorithm (different tile
shape, split-K factor, and therefore summation order) for M = 1, M = 25 and M = 250. The math is the same, but the
float sums round differently, so the same token's logits depend on how many other rows were in the call: whether
the prompt was prefilled in one chunk or several, whether decode ran alone or batched with other requests. Those
last-bit differences grow through dozens of layers and can flip a greedy pick at a near tie. That breaks prefix
reuse checks, speculative-decoding equality tests, and any test that compares greedy text.

There are two responses. Make the computation batch-invariant (always run the same shape or the same algorithm), or
accept the rounding and write tests that compare scores within a tolerance.

## How it works

**Fixed M shape (Nanbeige engine).** The Nanbeige4.3-33B engine in `dsx-nanbeige` runs every cuBLASLt projection
with a fixed 32-token M. Shorter work is padded to 32 rows; longer prompts are processed as 32-row chunks. Since the
shape never changes, the heuristic always returns the same algorithm, and each row's dot products are summed in the
same order whether the row arrived alone or with 31 others. The validation receipts show bit-identical final
logits across all 166,912 vocabulary entries for a 25-token prompt and a 250-token multi-chunk prompt, batched vs
sequential. Before the fix, different algorithm choices made the differences "grow through the network".

**Pinned algorithm (pocket-engine, rejected).** For FP8 serving of Qwen3.5, pocket-engine tried keeping natural
shapes but pinning one cuBLASLt algorithm per matrix regardless of row count (`POCKET_FP8_PIN`, tried at 64 and 256
in `fp8_plan`). It did not work: the remaining BF16 GEMMs still varied with batch size, and making them all
invariant would need kernel changes that vLLM does not guarantee either. The experiment was reverted the same
minute.

**Score-tolerance tests (pocket-engine, kept).** `tests/gpu.rs::batching_does_not_change_predictions` scores the
same teacher-forced tokens alone and together with other requests (prefix cache off, so a cached prefix cannot move
tokens into a shared step), then compares:

- BF16 and GGUF: every pick must match unless the reference's top two are within `TIE_GAP = 0.126` (one BF16 step),
  and the median absolute log-probability difference must be under 0.01.
- FP8 weights, FP4 activations or FP8 KV cache: `close_enough(..., 90, 0.03)`, at least 90% of picks agree and the
  median log-prob difference is under 0.03. The comment explains why: these formats magnify last-bit GEMM
  differences about as much as their own error against BF16.

## Why it fits the hardware and the model

The problem comes from the library, not the GPU: cuBLASLt on any architecture chooses per shape. FP8 makes it
visible sooner because rounding activations to E4M3 (3 mantissa bits) turns a last-bit difference in a GEMM output
into a whole quantization step in the next layer's input. Padding to a fixed M is cheap for a single-user engine
like the Nanbeige one, where decode is memory-bound and 32 rows cost about the same weight traffic as one; it is
expensive for a batched server whose prefill wants large M.

## Results

| Project | Approach | Result | Conditions |
|---|---|---|---|
| Nanbeige (dsx-nanbeige) | fixed 32-row M | bit-identical logits, 166,912 vocab entries, batched vs sequential | RTX 5090, BF16, 25- and 250-token prompts, 8K context; live API 43.86 tok/s |
| pocket-engine | pin one FP8 algorithm per matrix | batched vs solo greedy still diverged at token 10; reverted | RTX 5090 (`CUDA_COMPUTE_CAP=120a`), synthetic Qwen3.5-2B FP8 |
| pocket-engine | score test with tie gap / tolerance | default in the GPU suite | all supported models; FP8/FP4/KV-FP8 use the looser bar |

## Tradeoffs and pitfalls

- Fixed shapes waste compute when fewer than 32 rows are live, and the Nanbeige engine later gave up bitwise
  equivalence when it moved to larger prefill batches and quantized attention. Changing verification shapes also
  changed free-running greedy output, so a fixed-shape guarantee covers only the paths that use the fixed shape.
- Pinning only the FP8 GEMMs is not enough when other GEMMs (BF16 projections, attention) still vary. Batch
  invariance is all-or-nothing across every reduction in the forward pass.
- Do not compare greedy text across batch shapes with FP8. Use teacher forcing and compare picks and log-probs, with
  an explicit near-tie allowance.
- vLLM itself is not batch-invariant: the switchyard accuracy receipt records vLLM BF16 producing different single
  versus batched sequences on five of 16 cases.
- qfnx later added an opt-in `batch_invariant` mode (`--exact-spec`) so speculative verify rows equal T=1 decode bit
  for bit; it costs about 0.9 ms per 16-layer T=5 verify step. See
  [exact-spec-batch-invariant-verify](../speculative/exact-spec-batch-invariant-verify.md).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Batching tests compare log-probs alone vs in a batch](<../methodology/batch-invariance-score-test.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)
- [Deterministic fixed-order reductions instead of float atomics](<./deterministic-fixed-order-reductions.md>)
- [Pad tiny-M GEMMs to dodge a cuBLAS kernel-selection cliff](<../gemm-gemv/pad-m-to-dodge-cublas-cliff.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<../gemm-gemv/cublaslt-offline-algorithm-search.md>)
- [Teacher-forced accuracy against a reference implementation](<../methodology/teacher-forced-reference-accuracy.md>)

<!-- END GENERATED REFERENCES -->
