---
id: per-format-kernel-specialization
name: Compile the expert GEMV body separately per weight format
category: gemm-gemv
secondary_categories:
  - moe
  - low-level-gpu
summary: Make the weight format a template parameter of the MoE expert GEMV body and dispatch once
  per block, instead of branching on a runtime format inside the inner loop; on MI325X this turned
  the loop into straight-line code, cut VGPRs 118 -> 110 and made the experts 4.9-8.7% faster at B =
  8-12 with identical numerics.
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - VGPR occupancy
  - wave64 uniform branching
  - masked loads
model_features:
  - MoE with mixed per-expert weight formats (MXFP4, 3-bit codebook CB3, 2-bit codebook CB2)
  - 384 routed experts + 1 shared
  - top-6
  - expert width 2304
  - hidden 5120
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - compile-time-shape-specialization
  - template-trip-count-instead-of-predicated-mma
  - amd-wvsplitk-gemv-decode-lessons
  - verify-pass-expert-gemv-tuning
  - ggml-iq-codebook-expert-kernels
  - token-count-bucketed-expert-kernels
  - interleaved-paired-ab-order-swap
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "MI325X, 8192 ctx ~4000: experts at B = 8 8.59 -> 7.84 ms (-8.7%), B = 12 10.9 -> 10.4 ms
      (-4.9%), B = 1 gate/up 1.30 -> 1.15 ms; KL 0.0758 unchanged"
lineage:
  origin: Original to the dsx AMD port (commit by the project team with Claude, 2026-10-23);
    compile-time specialization of a hot loop is a general compiler technique, and no outside source
    is cited.
  credit:
    - project contributors (dsx-amd session)
  confidence: medium
  source_urls: []
---

## What it does

dsx's AMD port runs DeepSeek-V4.1-Flash's routed experts on an MI325X with mixed weight formats per expert: MXFP4,
a 3-bit codebook (CB3) and a 2-bit codebook (CB2). The verify-pass expert GEMV (`vgemv_xg`) read each job's format
from its descriptor at runtime and branched on it inside the inner loop. The compiler then broke the loop into
dozens of small basic blocks with masked loads and kept registers live for every format's path. Making the format
a compile-time constant and dispatching once per block gives each format a straight-line inner loop.

## How it works

Before, `vgemv_xg_impl<R, G>` set `J.fmt = d[0]` from the job descriptor and tested `J.fmt == 1 / 2 / 3` at every
decode and scale step. After commit [revision omitted]:

```cpp
template <int R, int G, int FMT>   // FMT: 1 MXFP4, 2 CB3, 3 CB2
DEV void vgemv_xg_body(VJob J, int b, uint32_t cb3lo, uint32_t cb3hi, uint32_t cb2) {
    J.fmt = FMT;
    constexpr int NDW = FMT == 1 ? 4 : (FMT == 2 ? 3 : 2);   // dwords per weight fragment
    ...
    if (FMT == 1) a = fp4x8_to_fp8(cu.w[r][m]);              // resolved at compile time
    else { /* codebook index unpack; CB3 adds a third bit plane */ }
}

template <int R, int G>
DEV void vgemv_xg_impl(VJob J, int b, uint32_t cb3lo, uint32_t cb3hi, uint32_t cb2) {
    const int f = J.dyn[(size_t)(b / per) * (8 + 2 * 16 * G)];  // one job per block: uniform per wave
    if (f == 1) vgemv_xg_body<R, G, 1>(...);
    else if (f == 2) vgemv_xg_body<R, G, 2>(...);
    else vgemv_xg_body<R, G, 3>(...);
}
```

Each block handles one expert job, so the format is uniform across the wave and the outer branch costs nothing.
The `R` (16-row tiles per wave) and `G` (token groups of 16) template parameters were already compile-time; the
format joins them. The kernel decodes each weight fragment once and multiplies it into G token groups, so prompt
chunks (about 32 tokens per expert per 2,048 tokens) read each expert once.

## Why it fits the hardware and the model

On CDNA3 a wave's VGPR count sets how many waves fit per SIMD, and the GEMV needs many waves in flight to hide HBM
latency. A runtime format switch inside the loop forces the compiler to keep every path's temporaries alive and to
predicate loads, so VGPRs went up and the loop got many small blocks. Specialization removed both: VGPRs 118 -> 110.
It pays because the model mixes formats per expert, so a single kernel had to handle all of them; with one format
per model there would be nothing to specialize.

## Results

MI325X, DeepSeek-V4.1-Flash-1017, `bsweep 8192 4000 8 1,8,12 distinct` (context ~4000, distinct sessions), base
and specialized images reloaded and run interleaved twice (`DSXA_BGRAPH`), from amd/results/xgspec-2026-10-23.txt:

| Batch | Expert kernel time, base | Specialized | Change |
|---|---|---|---|
| B = 1 | gate/up 1.30 ms (per step, 40 launches) | 1.15 ms | -11.5% |
| B = 8 | gate/up + down 8.59 ms (mean of runs) | 7.84 ms | -8.7% |
| B = 12 | gate/up + down 10.9 ms | 10.4 ms | -4.9% |

Throughput per run moved accordingly, for example B = 8 352 -> 362 and 361 -> 375 total tok/s in the two
interleaved pairs. Quality was unchanged: top-256 KL 0.0758 on the Lucebox eval set
(`beval /data/models/lucebox/eval 8 1`, 8,184 tokens), top-1 agreement 0.882.

## Tradeoffs and pitfalls

- **Code size grows with the number of formats times the other template parameters**; three formats was cheap here.
- **Only works when the switch is uniform per block or wave.** Here one expert job per block made the format uniform;
  if a block mixed formats, the dispatch would diverge.
- **Measure interleaved.** Single runs moved by more than the effect (B = 1 step time ranged 11.9-14.8 ms across
  runs of the same image), so the commit interleaved the base and specialized images and compared kernel times.
- **Check numerics.** The change must not alter arithmetic order; KL was re-measured and unchanged.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Compile-time specialization of launch shapes and kernel variants](<../low-level-gpu/compile-time-shape-specialization.md>)
- [Template the per-item tile count instead of if(i<n) around MMA](<../low-level-gpu/template-trip-count-instead-of-predicated-mma.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<./amd-wvsplitk-gemv-decode-lessons.md>)
- [Multi-position expert GEMV prologue and occupancy tuning](<../moe/verify-pass-expert-gemv-tuning.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<../quant-weights/ggml-iq-codebook-expert-kernels.md>)
- [Token-count-bucketed expert kernel specializations](<../moe/token-count-bucketed-expert-kernels.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
