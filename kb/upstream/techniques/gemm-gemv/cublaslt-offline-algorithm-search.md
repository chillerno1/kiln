---
id: cublaslt-offline-algorithm-search
name: Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans
category: gemm-gemv
secondary_categories:
  - methodology
  - launch-fusion
summary: Enumerate every cuBLASLt algorithm configuration a shape accepts (algo id, tile, stages,
  cluster, split-K, reduction scheme, swizzle), time them offline under the same conditions as
  serving, and pin the winner per shape; it mostly pays by removing split-K reduce and memset nodes
  at small M, while at large M the default heuristic is usually within about 1%.
hardware:
  - H200 (sm_90a)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - RTX PRO 6000 Workstation (sm_120)
  - RTX 3090 (sm_86)
hardware_features:
  - cuBLASLt algorithm enumeration (AlgoGetIds / AlgoCapGetAttribute / AlgoConfigSetAttribute /
    AlgoCheck)
  - nvjet SM90 kernels
  - CUDA graphs
  - cold-L2 operand rotation
model_features:
  - dense BF16 projections at decode and verify widths
  - FP32 router as BF16 hi+lo
  - FP8 and MXFP8 projections
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge decode_layer, prefill_layer and bf16
    boards)
  - Qwen3.5-9B
  - Qwen3.6-27B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - cublaslt-hard-to-beat-dense-bf16-m128
  - pin-prepare-time-autotune-choices
  - pretransposed-nn-weight-layout-cublas
  - hipblaslt-tuning-override-table
  - gemm-library-silent-algorithm-traps
  - exact-fp32-router-bf16-hi-lo-split
  - l2-cold-weight-rotation-benchmarks
  - parameter-autotune-search-loop
  - split-k-cost-model-large-m
  - decode-gemv-split-k-sizing
  - perf-regression-check-per-gpu-baselines
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: pooler m128 no-split tile 25.5 -> 23.5 us; d16 layer 136.2 -> 133.3 us from a no-split nvjet
      64x16 pooler pick; o m256 pretransposed NN 9.456 -> 9.040 us; prefill (m753/m3012) and
      m128/m256 verify sweeps rejected (default within ~1%, ~2 us per layer left)
  - project: sass
    status: default
    date: 2026-10-13
    result: "as a benchmark baseline on RTX 5090: exhaustive search beats cuBLAS's own first heuristic
      pick by up to 1.63x (MXFP8 9b.gate_up M=1), typical 0-20%"
  - project: pocket-engine
    status: default
    date: 2026-10-16
    result: "decode tok/s at 1/16/64 in flight, tables on vs off: 5090 9B bf16 +1.6/+1.2/+5.9%; H100 27B
      bf16 +2.6/+2.5/+1.4%, H100 27B FP8 +2% at 64, H100 9B bf16 +1-3%; H200 27B Q4_K_M
      +0/+2-4/+1.6%, H200 9B Q4_K_M +3% at 64; PRO 6000 small models +2-5% at 1"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "per-kernel benches on the real RTX 3090 set the sm_86 kernel selection rules: T=1 Q8 GEMV
      710-780 GB/s; mma / split-K beat dp4a at T=4..8"
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: Algo66 PR128 batch3/tile134/stage35/custom0/swizzle0/cluster4 1.022275 (24.84 vs 25.328 us);
      T256 O 1.0155; QKV/PR/U no stable gain; 393 and 2654 validated configs found no better tile
lineage:
  origin: "cuBLASLt's algorithm-enumeration API is NVIDIA's. The exhaustive offline search with pinned
    descriptors was built independently in the project's projects (Muse Dev 2's lt_full/lt_inplace,
    the sass-gemm Phase 1 brief). Several Open Kernel Challenge contestants did the same and their
    measurements were folded in: ZhimaoL (SGLang fork commits 70270588, 5aa9deda: pinned
    no-workspace nvjet plans), Xuefeng-Zhu (zero-bias addmm forcing the bias epilogue), keell0renz
    (pinned plans, LESSONS.md), alygg77 (okc-muse-spark-kernels negative result: full sweep leaves
    ~2 us). pocket-engine's per-GPU table was motivated by Magnitude's install-time autotuning."
  credit:
    - NVIDIA cuBLASLt
    - the project's Muse kernel team (Dev 1, Dev 2)
    - ZhimaoL
    - Xuefeng-Zhu
    - keell0renz
    - alygg77
    - Tom Greenwald / Magnitude
  confidence: high
  source_urls:
    - https://github.com/ZhimaoL/sglang
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://github.com/magnitudedev/magnitude
    - https://magnitude.dev/benchmarks
    - https://x.com/tomgreenwald/status/2110718297255670071
---

## What it does

`cublasLtMatmulAlgoGetHeuristic` returns a handful of candidates chosen by NVIDIA's cost model, and the library (and
`torch.nn.functional.linear` on top of it) runs the first one. At decode and verify shapes (M of 1 to 256 rows against
weight matrices of 16-67 MB) that first pick is often a split-K kernel followed by a separate `splitKreduce` kernel,
sometimes with a 4-byte workspace memset in front, and inside a CUDA graph each of those is a node on the critical
path. The technique is to search the whole configuration space offline for each (layer, M) shape, time every
candidate the way serving will run it, and store the winning descriptor so the hot path replays it with no heuristic
call.

Across four projects the result is consistent. At small M the search finds a few microseconds per GEMM, mostly by
choosing a single-kernel, no-split-K, no-workspace plan. At prefill sizes (M in the hundreds to thousands) the
default heuristic is within about 1% and the search is not worth building. As a benchmarking tool, the exhaustive
winner is the honest baseline for any hand-written kernel, because the heuristic's first pick can be up to 1.63x
slower.

## How it works

**Enumerate.** For the problem's types and compute type, `cublasLtMatmulAlgoGetIds` lists the algorithm ids (up to
256 requested). For each id, `cublasLtMatmulAlgoCapGetAttribute` gives the lists of tile ids
(`CUBLASLT_ALGO_CAP_TILE_IDS`), stage ids (`CUBLASLT_ALGO_CAP_STAGES_IDS`), cluster shapes on SM90, split-K support,
the reduction-scheme mask and CTA swizzling support. The search takes the cross product, sets each config with
`cublasLtMatmulAlgoConfigSetAttribute` (`TILE_ID`, `STAGES_ID`, `CLUSTER_SHAPE_ID`, `SPLITK_NUM`,
`REDUCTION_SCHEME`, `CTA_SWIZZLING`, custom option) and keeps only what `cublasLtMatmulAlgoCheck` accepts within the
workspace limit. On H200 BF16 this is 1,629 valid configs for the stacked router GEMM and 1,789-2,309 per dense
projection shape. On the RTX 5090 the sass-gemm bench found about 15,000 candidates for BF16 and per-tensor FP8 and
about 2,600 for MXFP8.

**Prune.** sass-gemm's `cublas_bench.cu` first enumerates algo id x tile x stages x custom option, screens slow
problems (a call over 1.5 ms) on a reduced-K proxy, and only then sweeps split-K x reduction x CTA swizzle around the
best 12. Muse's `lt_full.py` samples to at most 300 configs per shape. Muse's `lt_inplace.py` is a narrower mechanism
test: it takes cuBLASLt's own 16 heuristic candidates and varies only split-K (1, 2, 3, 4, 6, 8) and the reduction
scheme, so the in-kernel `INPLACE` reduction can be compared with the separate-reduce schemes on otherwise identical
kernels; in that test every split-K reduction scheme lost to the no-split tile. pocket-engine does not enumerate exhaustively at all: it asks cuBLASLt for its top 16 heuristic candidates
per shape and row count (`CANDIDATES = 16` in `src/tune.rs`) and times those against cuBLAS's default, which keeps the
per-GPU tuning run short enough to do on every rented GPU type.

**Time like serving.** Every project timed candidates under the conditions of the real call, because standalone
numbers do not transfer:

- Muse: each candidate captured in a CUDA graph and replayed with cold L2, with an empty graph's time subtracted,
  against SGLang's default `x @ w.T`.
- sass-gemm: heuristic plus the best 4 finalists timed both cold (operand copies rotated through more than 3x the
  96 MB L2) and warm, in interleaved rounds with the hand kernels under test.
- pocket-engine: every matrix product the model runs is recorded while capturing the decode graphs and one
  step-sized prompt; each shape is then timed on the model's own weights, cycling through every layer's copy as
  serving does, replayed from CUDA graphs, over row ranges (1, 2, 3-4, ... 4096).

**Pin.** The winning descriptor is stored and replayed. In Muse the descriptor tuple (for example
`[66,20,1,0,0,4,35,0,2]`) is restored at prepare time and `_graft_lt_run` calls `cublasLtMatmul` with it directly. In
pocket-engine the winners merge into `tuning/cuda/<gpu>-<sms>.json` keyed by shape, heads and width, the server loads
its GPU's table at start (`POCKET_TUNING=0` turns it off, `POCKET_TUNING=FILE` picks one), and anything not listed
keeps the built-in rule. The table records the cuBLASLt version (`cublasLtGetVersion`), and another version falls
back to cuBLAS's own choice.

**Keep-rule.** pocket-engine accepts a candidate for a row range only if it is no slower at either end of the range,
at least 3% faster on average (`MIN_GAIN = 0.03`), gives the default's output, and confirms on a second timing pass.
Muse used its board-wide kill line instead: a lever below about 2% of the score was not built.

**Graph-node tricks found along the way.** A plan that needs no workspace drops the 4-byte memset node that
cuBLASLt otherwise puts in front of a split-K call. A plan without split-K drops the `splitKreduce` node. Xuefeng-Zhu
reported that calling `addmm` with a zero bias pushes cuBLASLt onto a single-kernel bias-epilogue plan instead of
split-K plus reduce (14.5 + 3.3 us -> 16.8 us); the Muse layer had no reduce kernel at T128 by then, so it did not
apply.

## Why it fits the hardware and the model

The win comes from the shape of decode GEMMs, not from the GEMM itself. At M = 16-32 a 67 MB pooler or 38 MB qkv
projection is weight-streaming bound and has too few output tiles to fill 132 SMs, so the heuristic reaches for
split-K, and the extra reduce kernel (about 1.8-3 us at these sizes, 4-6 us or 6.6-6.8 us per call measured by ncu
at m128) is a large share of a 10-25 us GEMM. A no-split tile that keeps the grid narrow but avoids the reduce can
win even though it streams more slowly. At M in the hundreds the GEMMs become tensor-bound (the Muse pooler-router
GEMM at m256 runs 19.3 GFLOP at 60-62% of 989 TFLOP/s), every candidate is near the same roof, and the heuristic is
already close. At prefill (M = 753 and 3012) split-K never won.

It needs a fixed set of shapes. Engines that capture decode graphs per batch width (as all of these do) have that;
an engine with arbitrary M per call would need row-range buckets like pocket-engine's.

## Results

| Project | Hardware | Shape / condition | Before -> after |
|---|---|---|---|
| muse-kernel | H200 | pooler m128, Lt tile 27 no split-K vs heuristic split pick | 25.5 -> 23.5 us (board +0.4%) |
| muse-kernel | H200 | d16 decode layer, pooler moved from nvjet 128x16 splitK4 + reduce to nvjet 64x16 no-split | layer median 136.2 -> 133.3 us |
| muse-kernel | H200 | o projection m256, pretransposed NN coopA plan, 32 balanced pairs | 9.456 -> 9.040 us (x1.0354, CI 1.0156-1.0426) |
| muse-kernel | H200 | decode picks at m16-m256 (lt_inplace) | 0.3-4 us per GEMM, -15% on pooler m128 |
| muse-kernel | H200 | prefill m753/m3012, all four dense projections (dense ~214 us at turn 1 vs a ~180 us compute floor; picks had been predicted at -5 to -10%) | default within ~1%; ~2 us at turn 1, ~4.6 us at turn 4 (~+0.1% score): rejected |
| muse-kernel | H200 | m128/m256 verify GEMMs, full sweep (alygg77 base, Muse hj loop) | v32s -1.97/-2.16 us, v32f -2.8/-3.4 us; ~2 us per layer total; no split-K in the top 60; rejected |
| muse-kernel | H200 | split-K combine removal in the d16/d32 dense chain (alygg77 entry 7, earlier kernel base) | exposed combine 0.00 us on 6 of 6 rows; only the qkv reduce was exposed (1.25-1.47 us); ceiling ~0.12% of the d16 board |
| muse-kernel | H200 | uncompressed cuBLASLt route search at m256 (alygg77) | lost: qkv 1.12-5.03 us slower than the shipped route |
| muse-kernel | H200 | FP32 router as stacked N=512 [hi;lo] GEMM + add, 1,629 configs | best config [66,17,35,0,8,4] 11.52 us at m128 (control 12.42), 13.25 at m256, vs an 8.0/9.5 us budget; error 3.8e-6/5.3e-6 vs FP64: rejected |
| sass | RTX 5090 | Qwen3.5-9B / Qwen3.6-27B projections, exhaustive vs first heuristic | up to 1.63x (MXFP8 9b.gate_up M=1), 1.61x (MXFP8 27b.qkv M=512), 1.59x (27b.down M=2048); typical 0-20% |
| pocket-engine | H100 (2026-10-13 probe, before the tuner) | Qwen3.8-27B bf16 projections, `cublasGemmEx` vs best of cuBLASLt's top 8 heuristic picks, M = 64-4,096, zeroed operands, warm L2 | mostly within ±1-2%; down_proj (N 5120, K 17408) +10/+10/+12% at M = 64/128/256 (71.8 -> 64.7, 75.0 -> 67.8, 88.1 -> 77.4 us); N 34816 (fused gate-up) +6% at M 4,096; cuBLASLt's top-1 tracked `gemmEx` within about 1%, except 2-3% slower at M 4,096 on two shapes |
| pocket-engine | 5090, H100, H200, PRO 6000 | serving A/B, decode tok/s at 1/16/64 in flight | 5090 9B bf16 +1.6/+1.2/+5.9%; H100 27B bf16 +2.6/+2.5/+1.4%, 27B FP8 +2% at 64, 9B bf16 +1-3%; H200 27B Q4_K_M +0/+2-4/+1.6%, 9B Q4_K_M +3% at 64; PRO 6000 small models +2-5% at 1 |

The Muse numbers above came out of a larger finding: the in-layer saving was about 35% smaller than the standalone
saving, because neighbouring kernels (the router on a side stream sharing HBM, attention) change what the GEMM sees.
The pooler at d16 ran about 19-20 us in-layer beside the router against 22.2 us for nvjet 64x16 alone. Dense
projections at d16/d32 took about 64.7 us against 41.0 us of pure weight streaming, roughly 23 us of ramp, tail,
reduce and router contention that no algorithm choice removes.

The router attempt shows the limit of a vendor GEMM. Its node breakdown at m128 was Memset 1.38 us +
`nvjet_sm90_tss_64x128` splitK 6.46 us + `splitKreduce` 1.86 us + add 1.66 us. Every split-K config still carried a
memset and a reduce node. No-split configs ran about 15 us because only 8-32 CTAs get work at N = 256. Two GEMMs
(beta = 0 then beta = 1) cost two full GEMMs, and concatenating [hi|lo] along K needs an x copy (3.5/4.7 us) dearer than
the add. The best config was 44% (m128) and 39% (m256) over budget, so the router became a custom kernel.

Rejected as a no-op: setting `CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET` to 12, 20 or 28 to leave SMs for the side-stream
router. With a fixed algorithm cuBLASLt did not change the pooler's grid or time (21.6-23.3 us at every value), and
d16 layer medians rose about 9 us at nonzero values because setting the attribute per call perturbed capture and
launch.

In pocket-engine the gains were low single digits because the hand-written rules were mostly right already. The
same tuning run also tuned non-cuBLAS settings (the GDN scan split, where the hand rule picked 4-way for the 27B and
2-way was 34% faster). About $8 of pod time covered three rounds on three rented GPUs.

qfnx applied the same idea to its own kernels rather than to cuBLASLt: env-gated benches (`QFNX_DENSE_BENCH`,
`QFNX_T16_BENCH`, `QFNX_LAYER_BENCH`, `QFNX_IMMA_BENCH`) run each kernel family at real model dimensions on the
target RTX 3090, and the per-arch selectors (`route_auto`, `gemv_q8`) take their thresholds from those runs, because
tuning on the RTX 5090 dev box did not transfer to sm_86. The 3090 bench found T=1 Q8 GEMVs at 710-780 GB/s (near the
936 GB/s bound) and that mma / split-K beat the dp4a choice at T=4..8; it also dropped the fused HC site on sm_86.

**rw lane sweep on the Muse decode layer (Nov 3, 2026).** Heuristic unbatched plans all lost (PR128 25.744 vs 26.208 us and similar). An exhaustive validated cublasLtMatmulAlgoInit sweep over Algo66 found PR128 batch3/tile134/stage35/custom0/swizzle0/cluster4 at 1.022275 (24.84 vs 25.328 us) and T256 O tile21/stage35/custom4/swizzle2/cluster2 at 1.0155 (11.952 vs 12.224 us); QKV, pooler and unpooler had no stable winner. A wider 393-config pass kept batch3 as best, and 2654 validated records over tile IDs 0..254 found no omitted tile that won (tile134/swizzle1 1.0033). The 19 non-Algo66 families found through AlgoGetIds/CapGetAttribute had zero valid PR128 batch-3 configs; their batch-1 bests were 2-3.7x slower (PR128 51.94 vs 25.55 us, PR256 101.09 vs 29.87 us).

## Tradeoffs and pitfalls

- **Tune on the model's real matrices, in the real composition.** pocket-engine's first version tuned GGUF switch
  points on single file tensors weighted equally. The model runs gate and up fused, so the tuned thresholds chose
  large int8 tiles at 16 rows and cost the 9B Q4_K_M 11-15% at 16 in flight on H100 and H200. The fix timed the
  model's own fused matrices and rejected any setting slower at any row count.
- **Noisy shapes keep the default.** The H100 27B Q4_K_M at 64 in flight was too noisy to judge (default runs of 773
  and 549 tok/s), so that table keeps the built-in thresholds there (the tested revision).
- **Pin offline; do not pick by timing at load.** Muse's trap list records that a tuner choosing routes in
  `prepare()` flipped on 1 prepare in 9, each flip costing 1.4-3.8 us, and that profiling flipped the T16/32/128
  policies. Record picks from a clean run and hard-code them by shape.
- **Standalone savings shrink in the layer** (about 35% in the Muse verify sweep). Judge a pick in the full layer.
- **A shape near the noise band needs a repeat.** Gains under about 1.5 us sat inside the Muse A/A band.
- **Raw cuBLASLt from fresh threads needs a context bind.** The Muse judge calls from new threads; raw cuBLASLt there
  needed `_k_ctx_bind`, a per-thread CUDA context bind.
- **Tables are tied to the library version.** pocket-engine's tables come from cuBLASLt 13.0 and are ignored on another
  version. A driver or CUDA upgrade silently returns to heuristic picks.
- **A weak baseline inflates wins.** sass-gemm timed its kernels against the exhaustive winner in the same interleaved
  rounds; against the first heuristic pick some of its wins would have looked up to 1.63x larger.
- **Layout is part of the search.** The Muse o-projection gain at m256 came from storing `W_o.T` pretransposed so the
  plan is `nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN` (no cluster, cooperative A) instead of the clustered
  TNT kernel. The handoff's premise (halving the CTA count) was wrong: both ran 128 CTAs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)
- [magnitudedev/magnitude](<https://github.com/magnitudedev/magnitude>)
- [Magnitude benchmarks](<https://magnitude.dev/benchmarks>)
- [Post by @tomgreenwald](<https://x.com/tomgreenwald/status/2110718297255670071>)

## Related techniques

- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Pin load-time timing-picked route choices](<../methodology/pin-prepare-time-autotune-choices.md>)
- [Pretransposed NN weight layout for cuBLASLt plans](<./pretransposed-nn-weight-layout-cublas.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<./hipblaslt-tuning-override-table.md>)
- [GEMM library traps that silently change algorithm or precision](<./gemm-library-silent-algorithm-traps.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<./exact-fp32-router-bf16-hi-lo-split.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<../methodology/l2-cold-weight-rotation-benchmarks.md>)
- [Typed parameter autotuning loops over kernel knobs](<../methodology/parameter-autotune-search-loop.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Quick perf regression check against per-GPU baselines](<../methodology/perf-regression-check-per-gpu-baselines.md>)

<!-- END GENERATED REFERENCES -->
