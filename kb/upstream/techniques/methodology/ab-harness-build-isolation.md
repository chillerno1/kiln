---
id: ab-harness-build-isolation
name: Build isolation for in-process A/B kits
category: methodology
secondary_categories:
  - low-level-gpu
  - serving-system
summary: When control and candidate CUDA extensions are built and loaded into one process for a
  paired A/B, give each variant its own extension cache directory, build every module with
  -fvisibility=hidden -fno-gnu-unique, and lock concurrent builders, because define-only cache keys
  and GNU-unique template statics silently run the wrong binary or the wrong launch settings.
hardware:
  - H200 (sm_90a)
  - any CUDA GPU
hardware_features:
  - CUDA graph capture
  - cudaFuncSetAttribute (dynamic smem)
  - torch.utils.cpp_extension.load_inline JIT builds
  - ELF STB_GNU_UNIQUE symbols
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge decode_layer, MoE, attention, prefill
    boards)
bottleneck: other
related:
  - aa-calibrated-keep-rule
  - runtime-kernel-image-swap
  - verify-emitted-code-before-inferring
  - server-reuse-persistent-jit-caches
  - binary-image-parity-harness
  - judge-faithful-timing-replica
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: GNU-unique symbols 69 -> 0, SASS identical; v59 boundary change re-measured x1.010-1.021
      (in-job number had understated it at +1.1-1.6%)
lineage:
  origin: "original to this project: found by the Muse decode_layer lane (Dev A / Dev C) on 2026-10-26
    when v71b's graph capture failed only when the control arm ran first"
  credit:
    - the project's Muse kernel team (Dev A, Dev C)
    - hj Codex worker smallt (build lock)
  confidence: high
  source_urls: []
---

## What it does

A paired A/B that builds the control and the candidate as two JIT CUDA extensions and loads both into one Python
process is the cheapest way to compare two kernels under identical conditions. It is also an easy way to measure the
wrong thing. The Muse kernel team hit three distinct ways in which the second arm silently ran code or state that
belonged to the first arm, or failed to build at all:

1. Two modules with same-named C++ template kernels shared one copy of their launcher's function-local statics.
2. The extension cache key hashed only the defines, so variants that differed only in source reused one binary.
3. Two threads building the same reader in parallel raced and left a missing shared object.

The fix for each is a build rule, applied in every kit, so that an in-process A/B is as isolated as the official
judge's one-submission-per-process run.

## How it works

**GNU-unique function statics.** On 2026-10-26 the decode-layer candidate v71b failed CUDA graph capture with
`cudaErrorStreamCaptureInvalidated`, but only when the control arm (v69) ran first. Renaming the namespace `fa` to
`fa71` fixed it. The first theory, ELF interposition of kernel host stubs, was wrong: `nm` showed the stubs were not
exported at all (the module exported only `PyInit_*`). The settled mechanism (Dev C): launcher templates such as
`fa::launch<...>` hold function-local statics (`::init`, the "already called cudaFuncSetAttribute" guard, and
`::resident`, a cached occupancy value). g++ emits those as `STB_GNU_UNIQUE` symbols, and glibc binds GNU-unique
symbols process-wide even across `RTLD_LOCAL` loads. The second arm's launcher therefore saw `init` already set,
skipped its own `cudaFuncSetAttribute` for dynamic shared memory, reused the first arm's occupancy, and its launch
failed during capture. Kernels themselves were not swapped.

A first fix that afternoon (15:12 PT, `kit/KIT.md` "per-arm modules") built the control arm's extensions under their
own names (`<name>_c`), so the two arms never share one `.so`'s C++ statics (cuBLASLt handle and workspace, stored
pointers, once-set PDL and cluster attributes). It cost one extra cached CPU build per control but did not cover
GNU-unique function statics, which bind across differently named `.so` files.

Fix, commit `[revision omitted]` ("builders: -fvisibility=hidden -fno-gnu-unique for every extension"): the three kit builders
pass `HIDDEN = ["-fvisibility=hidden", "-fno-gnu-unique"]` to the host compiler and
`HIDDEN_CUDA = ["-Xcompiler=-fvisibility=hidden", "-Xcompiler=-fno-gnu-unique"]` to nvcc, and export only the Python
entry points. Unique symbols in the bundle went from 69 to 0; the SASS of `fused_attn_pdl_v34` was unchanged
(522,630 lines).

Who is at risk: C++-mangled template kernels and launchers whose names match between arms (`fa::fused_attn`,
`boundary_cluster<...>`, CUTLASS `device_kernel<...>`). Not at risk: anonymous-namespace templates and `extern "C"`
kernels, and modules whose template arguments differ (the t16/t32/t128 modules differ by `TILE_N`, so their mangled
names differ).

**Extension cache key.** `torch.utils.cpp_extension.load_inline` named the MoE kit's extension by a sha1 of the
defines only. Two variants with the same defines and different source collided in the cache and the second arm
loaded the first one's `.so`. Rule: give each variant its own `TORCH_EXTENSIONS_DIR` (or put a hash of the full
source into the extension name).

**Parallel builders.** A `prepare()` that builds several readers in threads failed twice from cold caches with a
missing shared object, because two getters built the same reader at once. A host `threading.Lock` per reader fixed it.

A related rule from the same kits: hash each variant's built SASS on the box before timing it, so a wrong-binary
case shows up as identical hashes before any time is spent.

## Why it fits the hardware and the model

This is a toolchain and loader property, not a GPU one. Any project that loads multiple JIT-built CUDA modules into
one process can hit it: PyTorch extensions, CuPy RawModules with C++ templates, or plugin `.so` files. The hazard is
worst with CUDA graph capture, because launch-time state set by `cudaFuncSetAttribute` (max dynamic smem, carveout)
must be in place before capture, and a skipped call shows up only as a capture failure or as a silently different
occupancy.

## Results

| Case | Before | After |
|---|---|---|
| v71b graph capture with v69 control loaded first | `cudaErrorStreamCaptureInvalidated` | captures; 69 -> 0 GNU-unique symbols, SASS unchanged ([revision omitted]) |
| v59 boundary change, in-job A/B | +1.1% to +1.6% | re-measured cleanly with per-arm renamed templates: d1 sliding x1.0211, d1 full x1.0193, v1 sliding x1.0124, v1 full x1.0102, all CIs above 1, 58 checks |
| MoE variants with identical defines | second arm ran the first's binary | per-variant `TORCH_EXTENSIONS_DIR` |
| Cold `prepare()` with parallel builders | 2 failures (missing .so) | per-reader lock, no failures |

Jobs built before `[revision omitted]` that changed a kernel with launcher statics may have used the other arm's state (a
skipped smem attribute, the other arm's spin decision): v58/v59 and v60/v70 were flagged at risk. The kit's audit of
all 775 fast-path jobs found 27 exposed and none silently wrong: 13 had failed loudly, 9 were local-judge runs and 5
had identical code in both arms. Scored judge runs
were unaffected, since each submission runs in its own process; v69's 1.947x stood.

## Tradeoffs and pitfalls

- **Changing builder flags invalidates every cache key.** The `-fno-gnu-unique` change made cold decode jobs (22
  modules each) take 7 to 18 minutes, and both GPUs sat idle for about 20 minutes. Warm the cache with one dry-run
  build per board before resuming sweeps (supervisor LESSONS 55).
- **The single-submission rule covers this too.** The judge's process isolation does not protect a single submission
  that itself contains two same-named templates with different `Params` layouts; hidden visibility applies inside one
  file as well.
- **Renaming is a workaround, not the fix.** Renaming `fa` to `fa71` fixed v71b's capture, and per-arm renamed
  boundary templates gave the clean v59 re-measure, but the kit's notes record that a rename alone does not cover
  function statics of templates in other named namespaces. Every future arm would need the discipline; the compiler
  flags remove the class.
- **Wrong-binary bugs look like real results.** The understated v59 gain is the dangerous case: the A/B produced a
  plausible positive number, just the wrong one.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Runtime kernel image swap via env var for in-engine A/B](<./runtime-kernel-image-swap.md>)
- [Verify emitted code identity before inferring mechanisms](<./verify-emitted-code-before-inferring.md>)
- [Server reuse per build and persistent JIT caches in validation](<./server-reuse-persistent-jit-caches.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<./binary-image-parity-harness.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)

<!-- END GENERATED REFERENCES -->
