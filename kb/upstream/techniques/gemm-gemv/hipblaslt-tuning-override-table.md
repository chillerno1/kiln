---
id: hipblaslt-tuning-override-table
name: hipBLASLt per-shape tuning override table for decode batch sizes
category: gemm-gemv
secondary_categories:
  - serving-system
  - methodology
summary: hipBLASLt's heuristic ran some decode-sized BF16 products on MI325X at a third of the
  bandwidth they can reach, so pocket-engine logs the exact (m, n, k) shapes its decode graphs
  replay, benchmarks every hipBLASLt solution for each offline, bundles the fastest per shape in a
  table keyed by GPU arch and CU count, and points HIPBLASLT_TUNING_OVERRIDE_FILE at it at startup;
  the table must be regenerated for each ROCm release.
hardware:
  - AMD Instinct MI325X (gfx942, 304 CUs)
hardware_features:
  - hipBLASLt solution enumeration (hipblaslt-bench --algo_method all)
  - HIPBLASLT_TUNING_OVERRIDE_FILE
  - HIPBLASLT_LOG_MASK logging
model_features:
  - dense BF16 projections at decode batch sizes 8-256 rows
models:
  - Qwen3.5 9B
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - cublaslt-offline-algorithm-search
  - gemm-library-silent-algorithm-traps
  - pin-prepare-time-autotune-choices
  - prebaked-compile-cache-per-gpu
  - perf-regression-check-per-gpu-baselines
  - amd-wvsplitk-gemv-decode-lessons
  - parameter-autotune-search-loop
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "MI325X, ROCm 7.14: 27B 64-row o_proj 42.5 -> 22.1 us (best of 1,446 solutions); 27B +14%
      tok/s at 8 and 16 requests in flight; 9B +5 to +11% from 8 to 256; 4,096-row prompt chunks
      gained nothing"
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "MI325X 9B bf16: LM head at 64 rows 871 -> 483 us; kernel time under load 20.7 -> 17.1 s;
      +5-9% tok/s (140 at 1 request, 1,735 at 64)"
  - project: other:strata
    status: default
    date: 2026-10-05
    result: "Prompt (prefill) GEMMs on consumer Radeons, plain hipBLAS -> table: RX 7900 XTX 1.7K / 6.5K
      prompts 682 -> 1,038 / 857 -> 1,524 tok/s, 131K prompt 926 -> 1,687; R9700 32K 638 -> 1,177;
      RX 9060 XT 2,374 / 65K / 130K tokens 1.50x / 1.99x / 1.98x; Radeon 780M 4K 90 -> 187 tok/s;
      Strix Halo 3.1-14.1x per GEMM (median 6.2x)"
lineage:
  origin: hipBLASLt's offline tuning flow and override-file environment variable are AMD ROCm
    features; the shape harvesting from a live load test, the bundled per-(arch, CU) table and the
    startup hook are pocket-engine's.
  credit:
    - AMD ROCm hipBLASLt
    - pocket-engine sessions (project contributors)
    - Niko1221 and Strata contributors (AMD tables)
    - elightcap and schmittcn (gfx1030 rocBLAS tables)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://rocm.blogs.amd.com/artificial-intelligence/hipblaslt-tensilelite-tuning/README.html
    - https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/how-to-use-hipblaslt-offline-tuning.html
    - https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/reference/env-variables.html
---

## What it does

pocket-engine serves Qwen models on an MI325X with its own kernel for small decode batches and hipBLASLt for
products of 8 to 256 rows (the engine's graph batch sizes). hipBLASLt picks a solution per call with a heuristic.
For several of those decode shapes the heuristic's pick was far from the best available: the 64-row output
projection of the 27B model took 42.5 us with the default pick against 22.1 us for the best of its 1,446
solutions, about a third of the attainable bandwidth.

The fix is to tune offline for exactly the shapes the engine runs, bundle the winners in a table, and have
hipBLASLt load that table at startup through `HIPBLASLT_TUNING_OVERRIDE_FILE`.

## How it works

`scripts/tune_hipblaslt.sh MODEL...` has three steps:

1. **Harvest the real shapes.** For each model it starts `pocket-engine serve` with `HIPBLASLT_LOG_MASK=32`,
   `HIPBLASLT_LOG_FILE` and `POCKET_HIPBLASLT_TUNING=0` (so logging sees the untuned path), runs a short load test
   (`LOAD_CASES=1:8,16:64,64:128,128:256,256:512`), and stops the server. It parses `-m -n -k` from every logged
   matmul and keeps those whose n is one of `ROWS` (default `8 12 16 24 32 48 64 96 128 160 192 224 256`, the
   engine's CUDA-graph buckets). Fewer rows run on pocket-engine's own kernel and are not tuned.
2. **Search every solution.** For each (m, n, k) it runs `hipblaslt-bench` with the engine's exact layout and types
   (A transposed, BF16 in and out, FP32 compute and scale), `--algo_method all`, `--rotating 512` (rotating buffers
   so weights are not L2-resident), GPU timers, `--cold_iters 5 --iters 30` by default and
   `--skip_slow_solution_ratio 0.8`, writing the fastest to the tuning file via `HIPBLASLT_TUNING_FILE`.
3. **Bundle.** The output is copied to `tuning/hipblaslt-<arch>-<CUs>.txt`. The current table has 204 tuned rows,
   each a CSV line with the problem, the measured GB/s and us, the `solution_index`, `gcnArchName` and CU count.

Later options (the tested revision): `ROWS="4096 2048"` tunes other row counts such as prompt chunks, `SHAPES_FROM=FILE`
reuses the (m, k) pairs of an existing table instead of serving models, and `COLD_ITERS` / `ITERS` shorten timing
for large products.

At startup `use_tuned_gemms(arch, cus)` in `src/hip.rs` looks up `TUNED_GEMMS` by architecture (major * 10 + minor,
so 94 for gfx942) and CU count (304). The table is compiled into the binary with `include_str!`, written to a temp
file whose name includes a hash of its contents, and `HIPBLASLT_TUNING_OVERRIDE_FILE` is set to that path before
hipBLASLt reads it. It does nothing if the variable is already set (a user's own table wins) or if
`POCKET_HIPBLASLT_TUNING=0`. Shapes not in the table fall back to hipBLASLt's own choice.

**Prerequisite: get hipBLAS onto hipBLASLt at all.** pocket-engine's AMD backend maps cuBLAS calls to hipBLAS,
and hipBLAS runs on rocBLAS, whose own Tensile kernels picked poor tiles for decode's skinny products: the LM head at
64 rows took 871 us against 483 us through hipBLASLt (the tile vLLM's trace showed). `cublasCreate_v2` in
`src/hip.rs` therefore sets `ROCBLAS_USE_HIPBLASLT=1` before creating the handle, unless the environment already
sets it (commit [revision omitted], 2026-10-13). On the first MI325X profile at 64 in flight this cut total kernel time from
20.7 s to 17.1 s and raised 9B bf16 throughput 5-9% (140 tok/s at one request, 1,735 at 64). The tuned table later
rides the same route: hipBLAS -> rocBLAS -> hipBLASLt picked up the tuned solution (index 90428 in the first test)
with no change to the GEMM call sites.

**Which shapes to tune.** Logging a 9B load test found 1,005 distinct shapes, because mixed prompt-plus-decode steps
produce row counts from 5 to 512 and each mixed step logs every layer's shape once, which inflates rare counts. At
about 8 s per shape that would have taken two hours. The rule became the fixed row counts the decode graphs replay
(8 and up; 4 and fewer run the engine's own skinny kernel), about 78-90 shapes for 9B and 126 for 27B; LM-head
shapes took about 35 s each.

## Why it fits the hardware and the model

Decode GEMMs at 8-256 rows are skinny and memory-bound; the right solution is the one that streams the weight
matrix at full HBM bandwidth with the fewest wasted tiles, and a general heuristic tuned for large GEMMs often
misses it. A decode engine replays a small, fixed set of shapes (layers x graph buckets), so exhaustively tuning
them is cheap and the benefit applies to every step. Keying by CU count matters because the best tiling depends on
how many CUs the grid fills. The large prompt-chunk products (4,096 rows) are compute-bound and the heuristic
already handles them, which is why tuning them gained nothing.

## Results

| Model | Condition | Before -> after |
|---|---|---|
| Qwen3.8-27B | 64-row o_proj, single product | 42.5 -> 22.1 us (best of 1,446 solutions) |
| Qwen3.8-27B | decode throughput, 8 and 16 requests in flight | +14% |
| Qwen3.5 9B | decode throughput, 8 to 256 in flight | +5% to +11% (docs/usage.md says 5 to 15%) |
| any | 4,096-row prompt chunks | no gain; hipBLASLt's own picks hold |
| all | tuned vs heuristic solutions for 8-256 rows | up to 1.9x per product (src/hip.rs comment) |
| Qwen3.5 9B | rocBLAS (Tensile) -> hipBLASLt routing via `ROCBLAS_USE_HIPBLASLT=1`, 64 in flight | LM head 871 -> 483 us at 64 rows; kernel time 20.7 -> 17.1 s; +5-9% tok/s |

Against vLLM 0.31.0 on the same MI325X (round 6 of the project's benchmark rounds, tuned table on), 9B led vLLM at every
concurrency and 27B led from 8 to 256 in flight but trailed single-stream, 74 vs 76 tok/s.

**Strata on consumer Radeons (prompt GEMMs).** Strata ([Niko1221/Strata](<https://github.com/niko1221/strata>)), a hybrid CPU/GPU engine for
Qwen3.8-Flash-Next, runs its prompt-path dense products through hipBLASLt on RDNA3, RDNA4 and the APUs, and ships one
table per (architecture, hipBLASLt version), calibrated by its own `tune_hipblaslt` target from the shapes of the shipped
gfx1100 table. The table's second line names both (`STRATA_HIPBLASLT_TUNING_V1 gfx1201 100401`), and setup loads a table
only when they match the running library. The gains are for prefill-sized products, where pocket-engine's 4,096-row
chunks gained nothing on an MI325X, so the default heuristic is much further off on these cards and library builds:

| Table | Card, workload | Prompt speed, plain hipBLAS -> table |
|---|---|---|
| `gfx1100-hipblaslt-100401` | RX 7900 XTX, Swift 1.5 IQ3_XXS, 262K ctx, hipBLASLt 1.4.1, medians of 3 | 1.7K tokens 682 -> 1,038 tok/s; 6.5K tokens 857 -> 1,524 |
| 43-row revision | RX 7900 XTX, GSQ-RCO IQ2_XS, 3,151-token prompt | 711 -> 938 tok/s (+31.9%) |
| `gfx1100-hipblaslt-100500` | RX 7900 XTX, ROCm 10.2 nightly | 131,071-token prompt 926 -> 1,687 tok/s |
| `gfx1201-hipblaslt-100202` | R9700, IQ3_XXS, int8 KV | 32K prompt 638 -> 1,177; 7K 656 -> 1,164 tok/s |
| `gfx1201-hipblaslt-100500` | one R9700, 4,210-token prompts | 1,531 -> 1,590 tok/s (+3.9%) |
| `gfx1200-hipblaslt-100202` | RX 9060 XT, engine 0.1.31 | 2,374 tokens 396-398 -> 597-599 (1.50x); 65K 380 -> 754-757 (1.99x); 130K 363-370 -> 719 (1.98x) |
| `gfx1151-hipblaslt-100400` | Strix Halo (Radeon 8060S) | 3.1x to 14.1x per GEMM (median 6.2x); whole-model prompt not measured |
| `gfx1103-hipblaslt-100401` | Radeon 780M, Q2_0, 4K prompt | 90 -> 187 tok/s (277 with the WMMA opt-ins) |
| `gfx1150-hipblaslt-100401` | Radeon 890M (community) | 1.5-1.7x over 125-130 tok/s |

Tuning on the R9700 with hipBLASLt 1.2.0 or 1.4.1 gained 0 to 3% end to end, within noise, so no table ships for
those and that path uses plain hipBLAS; the 1.2.0 table was also not bit-identical (first-token KL 0.0157 mean against
plain over 24 prompts, top-1 the same 24 of 24).

**rocBLAS tables where hipBLASLt has no kernels (RDNA2).** hipBLASLt ships no gfx1030 kernels, and rocBLAS on gfx1030
has tuned kernels only for FP16-in / FP16-out GEMMs; Strata's FP16-in / FP32-out and BF16 prompt products ran generic
kernels about 6.6x slower. Strata therefore runs those GEMMs FP16 in and out (`STRATA_HIP_PROMPT_F16=1`, default on
RX 6000 and the Radeon 780M; RX 6700 XT 2K prompts 11-14% faster, KL 0.00549 against 0.00621 for the old route) and
tunes rocBLAS the same way: `tune_rocblas` times rocBLAS's default kernel and every listed solution for 14 shapes at
12 token buckets (T = 256 ... 16,384, about 15 minutes), checks the winner's output against the default, and writes a
row only where it beats the default by 5% (`--min-gain 1.05`). A row matches N, K and ldy exactly and T to the nearest
bucket; a solution rocBLAS refuses at run time falls back to the default kernel for that call, and after three
refusals for good. Contributors' gfx1030 tables cut prompt GPU time 12-18% below 1,152 tokens and 2-9% above.

## Tradeoffs and pitfalls

- Solution indices are specific to the hipBLASLt build. The table was made with ROCm 7.14; after a ROCm upgrade the
  indices can point at different or missing kernels, so retune per release.
- The table is keyed by arch and CU count; a different SKU (other CU count) silently gets no table and runs the
  heuristic.
- Tune with the same layout, dtypes and compute type the engine uses, and with rotating buffers; a benchmark with
  L2-warm weights picks solutions that win only when weights fit in cache.
- Harvest shapes with tuning disabled (`POCKET_HIPBLASLT_TUNING=0` in the script) so the log reflects the real
  call sites, not the override.
- Only the graph-bucket row counts are tuned. A request mix that produces other row counts misses the table.

- **A version string is not a build identity (Strata, rocBLAS).** rocBLAS solution indices index the kernel set the
  library was built with. A distribution or Nixpkgs rocBLAS 7.2.x reports a bare `5.2.0.` on every rebuild, so a
  rebuilt library can keep the version gate passing while every index names a different kernel. The symptom is quiet:
  `rocBLAS solution ... refused (status 11)` at each tuned shape, default-kernel fallbacks, no wrong results and no
  speedup. Retune against the exact library file the engine loads after any rebuild, even when the version string did
  not change.
- **The first case of a fresh tuning process times its baseline while the clocks are still ramping** (Strata), so time a
  heavy case first; the first prompt after a model load is not a measurement either.
- **Check coverage from the verbose log.** `STRATA_HIPBLASLT_VERBOSE=1` / `STRATA_ROCBLAS_VERBOSE=1` print the solution
  per shape (or the missing row) and a `tuned_launches=... fallbacks=...` summary; the shipped smoke tests check two rows
  and do not prove every solution id is valid.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [Customizing Kernels with hipBLASLt TensileLite GEMM Tuning - Advanced User Guide](<https://rocm.blogs.amd.com/artificial-intelligence/hipblaslt-tensilelite-tuning/README.html>)
- [Using hipBLASLt offline tuning — hipBLASLt 1.5.1 Documentation](<https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/how-to-use-hipblaslt-offline-tuning.html>)
- [hipBLASLt environment variables — hipBLASLt 1.5.1 Documentation](<https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/reference/env-variables.html>)

## Related techniques

- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [GEMM library traps that silently change algorithm or precision](<./gemm-library-silent-algorithm-traps.md>)
- [Pin load-time timing-picked route choices](<../methodology/pin-prepare-time-autotune-choices.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<../serving-system/prebaked-compile-cache-per-gpu.md>)
- [Quick perf regression check against per-GPU baselines](<../methodology/perf-regression-check-per-gpu-baselines.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<./amd-wvsplitk-gemv-decode-lessons.md>)
- [Typed parameter autotuning loops over kernel knobs](<../methodology/parameter-autotune-search-loop.md>)

<!-- END GENERATED REFERENCES -->
