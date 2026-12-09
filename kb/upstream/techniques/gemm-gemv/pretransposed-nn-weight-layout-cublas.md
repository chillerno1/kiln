---
id: pretransposed-nn-weight-layout-cublas
name: Pretransposed NN weight layout for cuBLASLt plans
category: gemm-gemv
secondary_categories:
  - methodology
  - serving-system
summary: Store a weight transposed and contiguous at prepare time so the library GEMM sees an NN
  instead of a TN problem and can pick (or be pinned to) a different kernel family; on H200 it won
  narrowly for the Muse o projection at m256 (9.456 -> 9.040 us) and lost slightly for the unpooler
  at prefill, so it is a per-shape experiment, not a rule.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cuBLASLt operand layouts (TN vs NN)
  - nvjet kernel families (coopA, cluster shape)
  - restored cuBLASLt algorithm descriptors
model_features:
  - dense BF16 projections (o, unpooler, pooler)
models:
  - Muse Spark challenge model (bf16_proj, prefill_layer)
bottleneck: compute
related:
  - cublaslt-offline-algorithm-search
  - cublaslt-hard-to-beat-dense-bf16-m128
  - gemm-library-silent-algorithm-traps
  - pin-prepare-time-autotune-choices
  - split-k-cost-model-large-m
  - interleaved-paired-ab-order-swap
projects:
  - project: muse-kernel
    status: opt-in
    date: 2026-10-26
    result: "o m256: 9.456 -> 9.040 us, x1.0354 (95% CI 1.0156-1.0426, 32 balanced pairs)"
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: "Unpooler prefill: T753 761.616 -> 762.853 us (+0.16%), T16384 9052.352 -> 9074.913 us
      (+0.25%), all balanced observations negative"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: "FP32 pooler/router: batch partition T128 .599-.875, T256 1.0006/.9978; prepared NN weight
      layout best .849/.684; activation-first row-major best .851/.679"
lineage:
  origin: Original to the project's Muse teams (Codex prefill team for the unpooler; Claude Dev team
    for o m256). A public OKC competitor repo (iyerramji/open-kernel-challenge) reported a similar
    pre-transposed W win for the cuBLAS pooler (M128 25.5 -> 22.9 us, M8 21.5 -> 19.8 us) and a 5.7%
    loss on QKV M256.
  credit:
    - the project's Codex team (prefill)
    - the project's Claude Muse devs (Dev 1, Dev A, Dev B, Dev 2)
    - iyerramji (open-kernel-challenge, pooler data points, from the 2026-11-01 extraction of public OKC repos)
  confidence: high
  source_urls:
    - https://github.com/iyerramji/open-kernel-challenge
---

## What it does

PyTorch stores a linear layer's weight as `[out, in]` and calls the BLAS with the weight transposed (a TN problem
in cuBLAS's column-major terms). cuBLASLt's heuristics and its list of available kernels differ by operand layout.
If `prepare()` (the one-time setup before timing) creates a contiguous transposed copy `W.t().contiguous()`, the
call becomes NN, and a different nvjet family becomes reachable. The arithmetic and the bytes read are the same; only
the kernel the library runs changes.

## How it works

1. At prepare time, build the transposed twin once. It is lossless: all 33,554,432 BF16 values of the unpooler
   twin matched the original bit for bit. It costs extra memory (64 MiB for the unpooler, 16 MiB for `W_o.T`
   `[1024, 8192]`) unless the original is dropped.
2. Route the one projection through `torch.mm(x, W_t)` or a raw cuBLASLt call with NN layout. For o m256 the team
   restored a saved cuBLASLt algorithm descriptor (`[66,20,1,0,0,4,35,0,2]`, workspace 0 B, FP32 accumulation, no
   TF32) so the plan is fixed rather than re-chosen by the heuristic.
3. Before writing GPU code, confirm on the CPU that the installed Torch/SGLang path actually reaches a distinct
   library operand layout. The prefill team did this as a source discriminator: SGLang's dispatch at line 316 falls
   through to `F.linear`, its Hopper GEMV predicate accepts only M1, and the question was whether ATen would consume
   a contiguous BF16 `W.T` directly.

## Why it fits the hardware and the model

The win, when there is one, comes from the kernel variant, not from the layout itself. For o m256 the trace
showed the control running `nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TNT` (128 CTAs as 2x1 clusters) and the
candidate `nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN` (128 CTAs, no cluster, cooperative A operand). The
handoff had predicted a 256 -> 128 CTA reduction; that premise was wrong (the control already ran 128 CTAs), and the
0.42 us came from the unclustered coopA kernel. When the TN path already gets a good kernel, as for the unpooler,
the NN twin buys nothing.

## Results

| Shape | Control | NN candidate | Verdict |
|---|---:|---:|---|
| o projection m256 (bf16_proj case 26) | 9.456 us | 9.040 us | x1.0354, CI 1.0156-1.0426, 32 balanced pairs; passes the handoff rule narrowly (saving 0.416 us >= 0.4 us); needs all-30-case qualification before promotion |
| unpooler, prefill T753 | 761.616 us | 762.853 us | +0.16% slower |
| unpooler, prefill T16384 | 9052.352 us | 9074.913 us | +0.25% slower; all six adjacent balanced observations below 1; rejected under the first-screen clear-loss rule |
| pooler M128 (public OKC data) | 25.5 us | 22.9 us | 1.11x, reported by [iyerramji/open-kernel-challenge](<https://github.com/iyerramji/open-kernel-challenge>) (`w.T.contiguous()` then `torch.mm`, cuBLAS picks `_NNT` kernels) |
| pooler M8 (public OKC data) | 21.5 us | 19.8 us | same repo |
| QKV M256 (public OKC data) | 19.84 us | 20.97 us | 5.7% slower in the same repo, so it kept the original layout at M >= 192 |

**Muse decode layer (Nov 2, 2026).** For the FP32 pooler/router call, re-laying the prepared weights for an NN cuBLASLt call lost (.849 at T128, .684 at T256), and an activation-first row-major form lost the same way (.851/.679). Batch-partitioning the call lost .599-.875 at T128 and was flat at T256 (1.0006/.9978).

## Tradeoffs and pitfalls

- Memory: a twin per transposed tensor unless the original is freed; at 64 MiB per unpooler and a tight memory
  budget this matters.
- The first unpooler packet measured the wrong code: the editable install's finder pointed at another checkout
  than the one pinned. Bind and log the identity of the source actually loaded (checkout commit, dispatch line,
  Torch git hash) in every result.
- Isolated projection wins do not transfer automatically; the team's earlier pooler/router composition failure is
  why they insisted on complete-call measurement.
- Pin the algorithm (restore the descriptor) rather than trusting the heuristic to keep picking the good kernel.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [iyerramji/open-kernel-challenge](<https://github.com/iyerramji/open-kernel-challenge>)

## Related techniques

- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [GEMM library traps that silently change algorithm or precision](<./gemm-library-silent-algorithm-traps.md>)
- [Pin load-time timing-picked route choices](<../methodology/pin-prepare-time-autotune-choices.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
