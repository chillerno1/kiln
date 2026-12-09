---
id: gemm-library-silent-algorithm-traps
name: GEMM library traps that silently change algorithm or precision
category: gemm-gemv
secondary_categories:
  - methodology
  - numerics
summary: "A GEMM library's API name is not proof of what runs: CUTLASS's StreamK scheduler can
  resolve to plain Split-K or data-parallel and serializes its reduction by default, and DeepGEMM's
  BF16 entry point first routes through cuBLASLt with a FAST_TF32 compute enum; check the selected
  kernel, reduction mode and compute type before attributing a timing or accuracy result to a
  library."
hardware:
  - H200 (sm_90a)
  - any CUDA GPU
hardware_features:
  - CUTLASS 3.x SM90 tile schedulers
  - cuBLASLt heuristics and compute types
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (challenge shapes)
bottleneck: other
related:
  - verify-emitted-code-before-inferring
  - stream-k-and-tile-stealing
  - cublaslt-hard-to-beat-dense-bf16-m128
  - cublaslt-offline-algorithm-search
  - hipblaslt-tuning-override-table
  - pad-m-to-dodge-cublas-cliff
  - in-gemm-last-cta-split-k-reduce
  - split-k-cost-model-large-m
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "Rule adopted, not a speedup: at Muse's m128 shapes CUTLASS stream-K degenerates to split-K
      with a serial deterministic chain and a memset node per launch, so it was not copied"
lineage:
  origin: Xuefeng Zhu's public open-kernel-challenge repo (experiment 067) verified both traps against
    pinned CUTLASS v4.8.1 (91843b7) and DeepGEMM (5081f85) source.
  credit:
    - Xuefeng Zhu (OKC participant)
    - NVIDIA CUTLASS
    - DeepSeek DeepGEMM
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cutlass/blob/91843b71d90737e0a9b86f7d9df213cff5a3526f/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp#L185-L253
    - https://github.com/NVIDIA/cutlass/blob/91843b71d90737e0a9b86f7d9df213cff5a3526f/include/cutlass/gemm/kernel/tile_scheduler_params.h#L801-L925
    - https://github.com/Xuefeng-Zhu/open-kernel-challenge
    - https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/csrc/apis/gemm.hpp#L488-L534
    - https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/csrc/jit_kernels/impls/smxx_cublaslt.hpp#L42-L105
---

## What it does

This is a checking rule, not a kernel. When a kernel team compares "our kernel vs CUTLASS stream-K" or "vs
DeepGEMM BF16", the comparison is only meaningful if the library actually ran the algorithm its API name
suggests, at the precision the caller assumed. Two widely used libraries can silently do something else:

1. **CUTLASS 3.x SM90 StreamK scheduler.** With `splits > 1` under the Heuristic decomposition it selects
   ordinary Split-K, and that combination is invalid with an explicitly requested StreamK. Even with `splits = 1`
   the selector can resolve to data-parallel or Split-K. Genuine stream-K also uses a workspace and barriers,
   which cost time of their own.
2. **DeepGEMM BF16 GEMM.** The BF16 dispatch first uses cuBLASLt whenever nondeterministic mode, full-device
   runtime availability and a supported alpha epilogue allow it. The identity case supplies alpha = 1 and
   determinism defaults to false, so a default call usually is cuBLASLt. Only after bypassing that route does
   SM90 use DeepGEMM's native TMA kernel. The cuBLASLt wrapper asks for one heuristic, allows NONE / COMPUTE_TYPE
   reduction, and uses a FAST_TF32 compute enum for non-block-scaled inputs.

## How it works

Treat a library call as an unknown kernel and establish three facts before using it as a baseline or a
building block:

- **Which kernel ran.** Read the dispatch code at the pinned commit (the scheduler selector, the API entry
  point), and confirm at runtime with nsys/ncu kernel names or the library's logging (cuBLASLt/hipBLASLt log
  masks print the chosen algorithm).
- **Which decomposition and reduction.** For split-K or stream-K, find the reduction mode and where partials go.
  CUTLASS SM90 stream-K defaults to `ReductionMode::Deterministic`: each split waits (`wait_eq(K_idx)`) for the
  previous one, a serial chain. Its lock workspace is zeroed by a memset on every launch (one extra graph node,
  about 1 us), and the separate-reduction mode is hard-disabled (`should_perform_separate_reduction` returns
  false, "pending fixes").
- **Which compute type.** A FAST_TF32 compute enum on BF16 inputs does not by itself prove precision loss, but it
  needs an exact-input check before the call is used where bit-exact or FP32-faithful results are required.

## Why it fits the hardware and the model

Small-M decode and prefill shapes are where these traps bite. CUTLASS's stream-K heuristic uses stream-K only for
the partial last wave unless that tail is at least half full (`tile_scheduler_params.h:1080-1110`). Muse's m128
projections have 18-64 tiles of 128 x 128, less than one wave on 132 SMs, so every tile becomes stream-K with about
four peers, which in practice is split-K with a serial chain. Contest rules that require exact or deterministic
results (the Muse kernel challenge) make the compute type and reduction mode matter as much as speed.

## Results

No speedup is attributed to this rule. It changed decisions:

- Muse's split-K research (`pass2-bf16-splitk.md`) concluded "do not copy CUTLASS stream-K or CUTLASS/TRT-LLM
  serial split-K at this size": at these shapes the heuristic picks stream-K for every tile, the default
  reduction is a deterministic serial chain, and a memset node is added per launch. The team kept CUTLASS's
  striped register-order workspace layout and its `fence.acq_rel.gpu` + `red.relaxed.gpu.add` release pattern,
  and re-zeroed the workspace in-kernel instead (see [in-gemm-last-cta-split-k-reduce](<./in-gemm-last-cta-split-k-reduce.md>)).
- Xuefeng Zhu's audit notes that calling default DeepGEMM BF16 is not automatically a test of a distinct native
  kernel, so a "DeepGEMM vs cuBLASLt" comparison may compare cuBLASLt with itself.

## Tradeoffs and pitfalls

- The class or function name is not evidence. "StreamK" in a type name does not mean work-centric scheduling ran.
- Behaviour is version-specific. The traps were verified at CUTLASS v4.8.1 and DeepGEMM 5081f85; a judge or
  production environment may pin another version, so re-read the installed version rather than the newest
  public one.
- Related traps elsewhere in this library: hipBLASLt's heuristic picks ran some decode shapes at a third of the
  attainable bandwidth ([hipblaslt-tuning-override-table](<./hipblaslt-tuning-override-table.md>)); cuBLAS has kernel-selection cliffs at some tiny M
  ([pad-m-to-dodge-cublas-cliff](<./pad-m-to-dodge-cublas-cliff.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cutlass](<https://github.com/nvidia/cutlass>) — [Citation 1](<https://github.com/NVIDIA/cutlass/blob/91843b71d90737e0a9b86f7d9df213cff5a3526f/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp#L185-L253>), [Citation 2](<https://github.com/NVIDIA/cutlass/blob/91843b71d90737e0a9b86f7d9df213cff5a3526f/include/cutlass/gemm/kernel/tile_scheduler_params.h#L801-L925>)
- [Xuefeng-Zhu/open-kernel-challenge](<https://github.com/Xuefeng-Zhu/open-kernel-challenge>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/deepgemm>) — [Citation 1](<https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/csrc/apis/gemm.hpp#L488-L534>), [Citation 2](<https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/csrc/jit_kernels/impls/smxx_cublaslt.hpp#L42-L105>)

## Related techniques

- [Verify emitted code identity before inferring mechanisms](<../methodology/verify-emitted-code-before-inferring.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<./stream-k-and-tile-stealing.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<./hipblaslt-tuning-override-table.md>)
- [Pad tiny-M GEMMs to dodge a cuBLAS kernel-selection cliff](<./pad-m-to-dodge-cublas-cliff.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)

<!-- END GENERATED REFERENCES -->
