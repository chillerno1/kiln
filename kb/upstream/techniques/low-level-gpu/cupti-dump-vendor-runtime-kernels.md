---
id: cupti-dump-vendor-runtime-kernels
name: Disassemble vendor runtime-generated kernels via CUPTI module dump
category: low-level-gpu
secondary_categories:
  - methodology
  - gemm-gemv
summary: cuBLAS's fastest sm_120 GEMMs (nvjet kernels) are generated or loaded at run time and are
  not shipped as inspectable cubins, so a CUPTI injection library subscribes to the module-loaded
  callback, writes every loaded cubin to disk, and cuobjdump/nvdisasm then show the kernel's tile,
  stage, warp and barrier structure, which sass-gemm copied into its own mainloop; the dumps stay
  local and gitignored.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - CUPTI resource callbacks (CUPTI_CBID_RESOURCE_MODULE_LOADED)
  - CUDA_INJECTION64_PATH
  - cuobjdump / nvdisasm
  - ncu SourceCounters
model_features: []
models:
  - Qwen3.5 9B projection shapes (sass-gemm benchmarks, e.g. 9b.gate_up M=8192)
bottleneck: compute
related:
  - profile-on-real-hardware-first
  - ncu-executed-instruction-census
  - persistent-tma-mbarrier-ring-gemm-sm120
  - opaque-pins-and-warp-uniform-indices
  - sass-listing-and-cubin-patching
  - cublaslt-hard-to-beat-dense-bf16-m128
  - competitor-engine-mining
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: Revealed nvjet_sm120_tst_mma_256x128x64_2_64x64x64 (2 stages of 48 KB, 8 warps of 64x64,
      per-stage CTA barrier with thread-0 refill); copied as MODE 3 mainloop. The structure alone
      held ~470 TFLOP/s MXFP8; the later lean loop and opaque() pins reached 526 (cuBLAS 570) and
      parity after stream-K
lineage:
  origin: Original to the project's SASS Lab work (sass-gemm), using NVIDIA's documented CUPTI
    callback API. the project team explicitly allowed disassembling NVIDIA library binaries on this
    machine on 2026-10-13, relaxing the sass-lab brief's original constraint.
  credit:
    - the project team (permission and direction)
    - the project's SASS Lab / sass-gemm agents
    - NVIDIA (CUPTI)
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cupti/api
---

## What it does

When a hand-written GEMM trails cuBLAS, the fastest way to learn why is to read cuBLAS's kernel. On sm_120 the
winning cuBLAS kernels are "nvjet" kernels that cuBLAS loads or generates at run time, so there is no cubin in the
library file to run `cuobjdump` on. A CUPTI injection library can see every module the CUDA driver loads, including
those, and write each image to disk. After that, `cuobjdump -sass` or `nvdisasm` and ncu's source view show the
kernel's structure: tile shape, stage count, warp count, register count, barrier pattern and instruction mix.

## How it works

`tools/ktrace.cpp` builds into `target/libktrace.so`, loaded with `CUDA_INJECTION64_PATH=target/libktrace.so <cmd>`.
Its `InitializeInjection()` does two things:

1. Activity tracing: `cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)` with buffer callbacks, printing one
   line per kernel (name, grid, block, registers, static/dynamic smem, duration). `KTRACE_MAX` caps the lines
   (default 200).
2. Module dump: `cuptiSubscribe` plus `cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE,
   CUPTI_CBID_RESOURCE_MODULE_LOADED)`. When `KTRACE_DUMP=<dir>` is set, the callback writes `md->pCubin`
   (`md->cubinSize` bytes) to `<dir>/module_<id>.cubin`.

```cpp
static void CUPTIAPI on_resource(void*, CUpti_CallbackDomain dom, CUpti_CallbackId cbid, const void* data) {
  if (dom != CUPTI_CB_DOMAIN_RESOURCE || cbid != CUPTI_CBID_RESOURCE_MODULE_LOADED) return;
  const char* dir = getenv("KTRACE_DUMP");
  if (!dir) return;
  auto* md = (const CUpti_ModuleResourceData*)((const CUpti_ResourceData*)data)->resourceDescriptor;
  if (!md || !md->pCubin) return;
  // write md->pCubin, md->cubinSize to dir/module_<moduleId>.cubin
}
```

Run the cuBLAS benchmark with both variables set, find the module holding the kernel that the activity trace names,
then disassemble it. The agent also ran ncu with `-k regex:nvjet` (SourceCounters, WarpStateStats) on the same
benchmark to compare per-instruction stalls with its own kernel.

## What it showed

For the BF16 shapes, the fastest cuBLAS kernel was `nvjet_sm120_tst_mma_256x128x64_2_64x64x64`: only 2 stages of
48 KB (k = 64 per stage, 4 k-steps), 8 warps each computing 64x64. Its mainloop loads fragments into registers,
does one CTA barrier per stage, and has thread 0 refill the freed slot with full lookahead before the MMAs, with
LDSMs interleaved between the MMA bursts. The agent measured its own refill-after-barrier variant at a 1,408 ns stage
period against about 1,250 ns for nvjet and about 1,030 ns ideal, and found its kernel ran about 2x nvjet's instruction
count from redundant per-stage reads, recomputed swizzle math and rematerialized scale selectors where nvjet used
constant selectors via LDS.U16. For per-tensor FP8, cuBLAS ran at 630-700 TFLOP/s, above the 503 TFLOP/s peak of
`mma.kind::f8f6f4` with FP32 accumulation, which implied it used the full-rate block-scaled `QMMA.SF` with unit scales
(an inference from throughput, not read from the dump); sass-gemm's kernel now compiles to `QMMA.SF`, untimed when
the REPORT was written.

## Results

| step (sass-gemm REPORT, MXFP8 9b.gate_up M = 8192, locked 2.0 GHz) | TFLOP/s |
|---|---:|
| first working kernel (cuBLAS 570) | 470 |
| nvjet-style stage barrier, from the CUPTI dump | ~470 |
| lean hot loop: compile-time instrumentation, precomputed ldmatrix offsets, constant scale selectors | 472 |
| `opaque()` against rematerialization (registers 225 -> 174, loop 40% shorter) | 526 |
| later stream-K, larger tiles at default clocks | parity with cuBLAS |

The dump did not produce speed by itself; it told the agent which structure to copy and which instruction-count gap
to close, and the later steps closed it.

## Tradeoffs and pitfalls

- **Licensing.** Disassembly of NVIDIA libraries is kept local: the dumps go to `target/nv/`, which is gitignored, and
  NVIDIA-derived data is never published. The sass-lab brief originally forbade it; the project team relaxed that on 2026-10-13.
- CUPTI activity tracing adds overhead; time kernels with the benchmark's own timers or ncu, not with the trace.
- Copying the structure is not copying the schedule. The nvjet-style barrier alone left the stage period at 1,408 ns;
  the remaining gap was code generation (rematerialization, recomputed addresses), visible only by comparing SASS.
- Module ids change between runs; match kernels by name from the activity trace.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [docs.nvidia.com/cupti/api](<https://docs.nvidia.com/cupti/api>)

## Related techniques

- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<../methodology/profile-on-real-hardware-first.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell](<../gemm-gemv/persistent-tma-mbarrier-ring-gemm-sm120.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<../gemm-gemv/cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Competitor engine mining waves](<../methodology/competitor-engine-mining.md>)

<!-- END GENERATED REFERENCES -->
