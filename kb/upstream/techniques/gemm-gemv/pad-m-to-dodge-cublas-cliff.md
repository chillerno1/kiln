---
id: pad-m-to-dodge-cublas-cliff
name: Pad tiny-M GEMMs to dodge a cuBLAS kernel-selection cliff
category: gemm-gemv
secondary_categories:
  - speculative
  - methodology
summary: cuBLAS's heuristic picks a ~5x slower kernel for the skinny bf16 GDN in_proj_ba GEMM ([M,
  5120] x [5120, 96]) at M = 2..4, exactly the MTP-3 verify shape; zero-padding those batches to M =
  5 selects a sane kernel and cuts the GEMM from 1.80 to 0.24 ms per engine step on an RTX 3090.
hardware:
  - RTX 3090 (sm_86, 250 W cap)
hardware_features:
  - cuBLAS / cuBLASLt heuristics
  - CUDA graph replay
model_features:
  - Gated DeltaNet in_proj_b + in_proj_a (N = 2 x 48 = 96, K = 5120) left unquantized in W4A16
    checkpoints
  - 48 GDN layers
  - MTP-3 verify of 4 tokens
models:
  - Qwen3.8-27B (W4A16 AutoRound)
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
bottleneck: latency/launch
related:
  - cublaslt-offline-algorithm-search
  - cublaslt-hard-to-beat-dense-bf16-m128
  - batch-invariant-gemm-numerics
  - multi-token-gemv-weight-reuse
  - small-n-bf16-mma-gemv
  - marlin-w4a8-int8-activation
  - cuda-graphs-per-verify-width
projects:
  - project: other:hyperqwen
    status: default
    date: 2026-10-27
    result: "RTX 3090: in_proj_ba per call 23.8 -> 6.7 us at M = 2..4; per engine step 1.80 -> 0.24 ms;
      engine step 23.51 -> 22.39 ms (-4.8%) short prompt, 25.44 -> 24.47 ms (-3.8%) at 25k context"
lineage:
  origin: HyperQwen (syv-ai), a vLLM patch series for Qwen3.8-27B on one RTX 3090; the patch was first
    committed by Kenshin9977 on 2026-10-27 (a61b37e), got a LoRA dispatch fix by EmilienIT the same
    day and a re-cut against vLLM 0.32.0 by mhenrhcsen on 2026-10-30.
  credit:
    - Kenshin9977 (patch author)
    - syv-ai HyperQwen (Mads Henrichsen / mhenrichsen and contributors)
    - EmilienIT
    - mhenrhcsen
    - Michael Stufflebeam
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
---

## What it does

In the W4A16 Qwen3.8-27B checkpoints, the Gated DeltaNet `in_proj_ba` projection (in_proj_b and in_proj_a stacked,
N = 2 x 48 = 96, K = 5120) is left unquantized, so vLLM runs it through `F.linear` and cuBLAS. For M = 2, 3 or 4
rows cuBLAS picks `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8`, about 5x slower than the
kernel it picks one row either side. MTP-3 verifies 4 tokens per step, so every decode step paid the slow kernel in
all 48 GDN layers. HyperQwen pads those batches with zero rows to M = 5, runs the GEMM, and slices the extra rows
off.

## How it works

- The projection goes through a custom op, `vllm::gdn_ba_proj`, so the branch on batch size stays out of the
  compiled graph; a Python branch on `num_tokens` under vLLM's dynamic batch dimension would be specialised or
  guarded by the compiler.
- For 2 <= M <= 4 the op allocates `[5, 5120]`, copies the M real rows, zero-fills the rest, calls the GEMM and
  returns the first M output rows. Outside 2..4 it is plain `F.linear`.
- Only the plain unquantized, bias-free `in_proj_ba` on CUDA takes the op. Quantized ba projections, ROCm, XPU and
  CPU paths are untouched, and LoRA-enabled models keep the normal layer forward, because the adapter wrapper is
  installed after construction and a raw base-weight projection would drop its contribution.
- `VLLM_GDN_BA_PAD_SMALL_M=0` turns it off.

## Why it fits the hardware and the model

The cliff is a cuBLAS heuristic choice for one skinny shape on sm_86, not a property of the math: the shape is tiny
(96 outputs) and the slow kernel is a 16x16x16 WMMA tile config. Padding wastes 1-3 rows of trivial compute, which
is nothing next to a 5x kernel penalty. The model makes it matter: 48 GDN layers each call this GEMM every step,
and MTP-3 puts every verify step right at M = 4.

## Results

RTX 3090 (sm_86), torch 2.13.0+cu130 on the vLLM 0.31 image, `[M, 5120] x [5120, 96]` bf16, 48 calls replayed in
one CUDA graph, microseconds per call:

| M | 1 | 2 | 3 | 4 | 5 | 8 | 16 |
|---|---|---|---|---|---|---|---|
| cuBLAS | 3.9 | 23.8 | 23.8 | 23.8 | 4.9 | 5.0 | 5.3 |
| padded to 5 | - | 6.7 | 6.7 | 6.7 | - | - | - |

cuBLASLt via `torch.backends.cuda.preferred_blas_library` was no better: 26.9 us at M = 2..4.

Live server, torch profiler, `SPEC=mtp CTX=long PREFIX_CACHE=1`, thinking on, same prompts before and after:

| Metric | Before | After |
|---|---|---|
| in_proj_ba GEMM per engine step | 1.80 ms | 0.24 ms |
| engine step, short prompt (400-token generation) | 23.51 ms | 22.39 ms (-4.8%) |
| engine step, 25k-token cached document (300-token generation) | 25.44 ms | 24.47 ms (-3.8%) |

The rest of the step was unchanged (Marlin 18.46 -> 18.50 ms per step).

## Tradeoffs and pitfalls

- **Heuristic cliffs are version- and GPU-specific.** The cliff may not exist on other GPUs or cuBLAS versions;
  where it does not, the pad costs ~1.5 us per call (6.7 against 4.9). Re-measure the M sweep when the toolkit
  changes; the patch's "retires when" condition is a cuBLAS that picks a sane kernel at M = 2..4.
- **Numerics change slightly.** Padded rows are zeros and are sliced off, but the kept rows come from a different
  kernel and differ by bf16 rounding (max |err| 0.03 on outputs of magnitude ~1.5). Not batch-invariant against
  the M = 1 path.
- **End-to-end tok/s is a noisy check.** With sampling at T = 0.6 the run-to-run spread of accepted tokens per step
  exceeds 5%, so a plain tok/s A/B needs several runs; HyperQwen judged it by per-step profiler time.
- **Branching on batch size inside a compiled graph** gets specialised or guarded; hide it in a custom op.
- **LoRA wrappers bypass raw-weight fast paths**; EmilienIT's fix keeps LoRA models on the normal forward.
- **Sweep M before trusting a library GEMM at verify shapes.** The general lesson is to time every M the verify
  path can produce (1 to the draft length + 1), in a graph, because a heuristic can be fine at M = 1 and 5 and
  terrible in between.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<./multi-token-gemv-weight-reuse.md>)
- [Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K)](<./small-n-bf16-mma-gemv.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<./marlin-w4a8-int8-activation.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)

<!-- END GENERATED REFERENCES -->
