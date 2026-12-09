---
id: cluster-split-k-skinny-bf16-gemm
name: Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)
category: gemm-gemv
secondary_categories:
  - low-level-gpu
summary: For narrow skinny projections (pooler/unpooler at m128 on H200), stream W with TMA into SS
  wgmma, split K over a 2-4 CTA cluster and finish the sum deterministically over DSMEM in the same
  launch, replacing cuBLAS split-K plus its separate splitKreduce node; it beat cuBLASLt by ~10% on
  pooler m128 and lost by ~20% at m256 where x replication bounds it.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90, FlashInfer's published numbers)
hardware_features:
  - TMA 2D loads with SW128 swizzle
  - wgmma SS (m64nNk16)
  - thread-block clusters
  - DSMEM
  - mbarrier pipelines
model_features:
  - dense BF16 projections with large N and K (pooler 4096x8192, unpooler 8192x4096) at verify token
    counts
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_bf16_proj board and serving track)
bottleneck: memory bandwidth
related:
  - cluster-dsmem-split-k-combine
  - cublaslt-hard-to-beat-dense-bf16-m128
  - activation-tma-multicast-cluster
  - l2-x-reread-model-skinny-gemm
  - cluster-occupancy-query
  - swap-ab-mma-sync-tiny-token-tiles
  - cublaslt-offline-algorithm-search
  - deterministic-fixed-order-reductions
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: pooler m128 22.66-22.78 us vs cuBLASLt 25.02-25.31 (+10.4 to +11.1%), x1.151 in the final
      bf16 package; unpooler m128 left out (x1.021 on the board); m256 -18 to -21%
  - project: muse-serving
    status: planned
    date: unknown
    result: estimated 0.2-0.43 ms per cycle (+0.4 to +0.85% geomean) by removing cuBLAS split-K reduce
      kernels (7.3 us each for 8.4 MB, ~1.15 TB/s); unmeasured
  - project: muse-serving
    status: rejected
    date: 2026-11-18
    result: Installed FlashInfer 0.7.2 eager QKV (use_pdl=False) 29.120 / 41.120 us vs stock 20.576 /
      21.168 us at M16 / M32, 30 of 30 pairs slower; f900 QKV port 6.240 us median loss at M16;
      FlashInfer 0.7.5 WGMMA QKV held unbuilt (48,457 source bytes vs 15,642 B headroom); Astra's
      warp-MMA kernel won pooler / unpooler at M16/M24/M32 (e.g. +1.664 / +1.680 us at M16) and QKV
      M16 (+1.776 us) but lost QKV M32 and O; seven-case patch priced +0.124-0.155%, held below the
      0.200 ms cycle gate
lineage:
  origin: Nathen Fernandes' MIT dense-cluster BF16 source (muse-bf16-proj, his OKC v18 submission) for
    the Muse kernel board; FlashInfer's tinygemm_bf16 (tinygemm2_wgmma programs, a port of NVIDIA
    TRT-LLM's tinygemm2) for the serving track.
  credit:
    - Nathen Fernandes (muse-bf16-proj)
    - "FlashInfer contributors (tinygemm_bf16, PRs #8201/#8232/#8306/#8324/#8377/#8417)"
    - NVIDIA TensorRT-LLM (tinygemm2)
    - the project's Muse team (Dev A, Dev B)
  confidence: high
  source_urls:
    - https://docs.flashinfer.ai/generated/flashinfer.gemm.tinygemm_bf16.html
    - https://github.com/NathenFernandes/muse-bf16-proj
    - https://github.com/flashinfer-ai/flashinfer/pull/8201
    - https://github.com/flashinfer-ai/flashinfer/pull/8377
---

## What it does

Skinny GEMMs with few output columns per CTA and a long K (pooler: N 4096, K 8192) cannot fill 132 SMs without
splitting K. cuBLAS does that with a split-K GEMM followed by a separate `splitKreduce` kernel, plus a memset
node; on the Muse serving track each reduce cost 7.3 us for 8.4 MB (~1.15 TB/s). The single-launch alternative
splits K across the CTAs of one thread-block cluster and sums the partials over DSMEM in a fixed order inside the
same kernel, so there is no extra node, no global workspace and the result is deterministic.

## How it works

**Dense-cluster family (dc_kernel.inc).** Template config `<N, K, NR, G, TM, S, ST>`:

- NR = 64 weight rows per CTA, G = 64 or 128 (the K group), TM = token tile (128 or 256), S = cluster size = K split
  (1 or 2 in the winners), ST = pipeline stages (8-9 at m128).
- A TMA producer warp streams W and x tiles into an ST-deep ring; a consumer warpgroup runs SS wgmma (both operands
  from shared memory).
- The S CTAs of a cluster each cover K/S; at the end the partials are combined over DSMEM in a fixed order, then
  written as BF16.
- Shipped winners: pooler 128 = `<4096, 8192, 64, 64, 128, 2, 8, 539, 5>`, unpooler 128 =
  `<8192, 4096, 64, 128, 128, 1, 9, 539, 5>` (ST 8 as the fallback).
- ptxas: 58-172 registers, no spills over the 10 distinct configs.

**dc2wg (m256 attempt).** 128-row W x 256-token tiles, two consumer warpgroups (m64n256k16 SS each, SW128 TMA tiles),
K split over a 4-CTA cluster with a deterministic DSMEM completion, 154 registers. It was built to halve x traffic
per CTA at m256.

**FlashInfer tinygemm_bf16.** On SM90 `flashinfer/gemm/routergemm.py` dispatches to generated `tinygemm2_wgmma`
programs: PACKED, ACCUMULATORS_CN16/32 and CLUSTER tiles, the last splitting K over a cluster of up to 4 CTAs and
summing in rank 0, with a "paced ring fill" of the TMA ring. The programs arrived in a run of merged PRs on
Nov 1-2 2026: [#8201](<https://github.com/flashinfer-ai/flashinfer/pull/8201>) (sm_90a wgmma programs, bit-identical to `csrc/tinygemm2.cu`), #8232, #8306 (ring fill reordered,
interleaved packed tiles, re-measured routing), #8324, and [#8377](<https://github.com/flashinfer-ai/flashinfer/pull/8377>). [#8377](<https://github.com/flashinfer-ai/flashinfer/pull/8377>) is the paced fill: in the four
CLUSTER_S8U8_C4 programs (eight stages, cluster of 4) the producer issues ring stage s no earlier than s x d SM
cycles after the first copy, with d chosen from the grid size and stage count, so the first stage lands earlier and
the dependent wgmma chain starts earlier. On sm_90a 84 generated programs are chosen by host routing windows; shapes
outside them fall back to the mma.sync reference. Windows cover qkv N 2304, K 8192 at M 16-48 and
N 2880-4096, K <= 14336 at M 13-32; N 8192 (o, unpooler) is not covered. The PRs claim "at least 3% faster than the
reference kernel on H100, bit for bit equal" and, in the sweep's reading of [#8377](<https://github.com/flashinfer-ai/flashinfer/pull/8377>), 8.0 -> 5.4 us on one H100 shape.

## Why it fits the hardware and the model

At m128 the pooler is 67 MB of BF16 weights against 2 MB of x, so it is a weight stream. A K split of 2 doubles the
CTA count so all SMs stream, and a 2-CTA cluster keeps residency at 66 clusters (132 CTAs) on H200, one wave. Research pass 2 priced a 2-CTA DSMEM reduce at ~1.3 us, less than
cuBLAS's separate reduce node.

At m256 the same structure fails: each CTA streams its own copy of x (256 tokens x 4096 K x 2 B = 2 MB), so the grid
moves ~268 MB of x from L2 against 67 MB of W. Dev A measured ~4.5 TB/s of SM ingress there, the bound the
smem-resident compute floor had left out, while cuBLASLt's own tiling reaches ~5.5 TB/s of total ingress.

## Results

| case | conditions | result |
|---|---|---|
| pooler m128, `S 2, ST 8` | H200, real layer weights, cold in-graph, median of 21 (job fast-decode-989c1f3283fc) | 22.78 us vs cuBLASLt 66/27 25.31 us (+11.1%); confirm job 22.66 vs 25.02 (+10.4%); ST 7 +7.1% |
| pooler m128 in the final package | board's own timing (fast-bf16-7fbcdbef8be6) | x1.151 [1.121, 1.181] vs the scored control; package x1.031 overall |
| unpooler m128 | probe | +8.3% (ST 8), +10.2% (ST 9, one run); board only x1.021 [1.012, 1.033], left out |
| pooler / unpooler m256 | probe | 39.65 vs 31.20 us (-21%), 36.48 vs 29.73 us (-18%): killed |
| dc2wg pooler m256 | H200 | 70.4 us (S 4, 128 CTAs), 76.2 (ST 3), 51.6 (S 2, 64 CTAs) vs Lt 31.2; in one wave (112 / 96 CTAs) still 39.2 / 38.7 us: killed |
| Two-warpgroup compute floor | smem-resident operands, 132 CTAs | wg1 22.94 us, wg2 22.78 us (~900 TF): consumer count was not the cost |
| FlashInfer tinygemm_bf16 (external) | H100 | 8.0 -> 5.4 us on the PR's shape; ~58% of peak bandwidth on large shapes, same as cuBLAS on qkv / o_proj |
| FlashInfer [#8377](<https://github.com/flashinfer-ai/flashinfer/pull/8377>) paced ring fill (external, PR text) | H100, ten rows routed to CLUSTER_S8U8_C4, 7 rounds | 1.053-1.096x faster than #8324 and 1.234-1.503x faster than `csrc/tinygemm2.cu`; e.g. 1x128x14336 no bias 5.856 -> 5.344 us; all outputs bit-identical |
| FlashInfer TinyGEMM vs Fernandes v18 (OKC extraction) | H200 | 0.28-0.94x of v18 |
| tinygemm port for the serving track | 8x H200, SGLang | estimated +0.4 to +0.85% geomean; not built |
| Installed FlashInfer 0.7.2 tinygemm2, eager, `use_pdl=False` (serving, Nov 18) | one H200, QKV at M16 / M32, 256 MiB flush between calls, 30 pairs | 29.120 / 41.120 us vs stock 20.576 / 21.168 us (paired losses 8.368 / 19.888 us, all pairs slower); 288 / 576 CTAs, 199,040 B shared each; numerics passed. Graph census: 17.696 / 30.848 us vs AF's main+reducer union 13.311 / 13.824 us. Closed NOT_FASTER |
| f900 BF16 QKV port (serving, Nov 18) | one H200, M16 | 21.008 -> 27.152 us, 30 of 30 pairs slower (6.240 us median loss); M32 skipped. Killed |
| FlashInfer 0.7.5 WGMMA QKV (`ACCUMULATORS_CN16_NOBIAS_PDL`), source-only price | 36 / 72 CTAs at M16 / M32, one 64-output x 16-token tile per CTA over full K | needs 11.71 / 12.11 us complete call (overlap kept) to reach a 0.200 ms cycle gate; each active CTA would have to sustain 91-114 GB/s; 48,457 source bytes against 15,642 B of patch headroom. Held, 0 ms credit |
| Astra warp-MMA skinny kernel, 16 output columns per warp (serving, Nov 18) | one Lium H200, 20 alternating graph pairs per shape, cold weights | QKV M16 18.112 -> 16.288 us (20/20 faster), QKV M32 -2.016 us (0/20); pooler +1.664 / +1.312 / +0.672 us and unpooler +1.680 / +1.520 / +1.280 us at M16 / M24 / M32; O projection -0.304 / -0.960 us. Warpgroup (64-column) and dedicated-TMA variants lost; register-loaded activations lost all pairs (35.264 / 50.768 us). Seven-case patch modeled at +0.124-0.155% (4-user cycle advance 0.0879 ms vs a 0.200 ms gate): held |

## Tradeoffs and pitfalls

- Method error that inflated unpooler: Dev A's control arm called SGLang's dispatch, which allocates its own output,
  then copied it (`yc.copy_(_dispatch(...))`), adding a graph node and a 2 MB copy (~2 us) the candidate never paid.
  That explained +8-10% in the probe vs x1.021 on the board. Make control and candidate write the same buffer.
- The probe's max_abs vs control was only valid for each shape's first config (the control output was computed once
  per shape from that config's x).
- Stage depth matters: ST 6 / 4 lost at m128 (pooler -1.5%, unpooler -22%).
- 4-CTA clusters cap at 30 active on H200 at this smem size, so 32 clusters ran two waves (70 ~ 2 x 35 us).
- At TM < 256 the kernel re-reads W per token tile (TM 128 at m256: 2x the weight bytes, -24 to -44%).
- FlashInfer's programs ship in 0.7.3+; the judge image pinned 0.7.2 (older mma.sync kernel), so the programs must
  be copied in (Apache-2.0, a few KB each). They compile with `--use_fast_math`, which also enables FTZ in the FP32
  accumulator: recompile without it or get a ruling.
- FlashInfer's wins are only on narrow shapes; on large shapes it matches cuBLAS.
- Isolated component wins did not survive whole-cycle pricing on the serving stack. In the saved exact-AF schedule the
  router branch caps the pooler branch's advance at about 2.6-2.7 us for all 62 layers together, so even full credit
  for the unpooler wins moved the 4-user cycle only 0.0496 -> 0.0879 ms (see serving-workload-timing-model-lever-pricing).
  Multiplying a paired per-call saving by 62 layers (0.3174 ms at M16) overstated it several times.
- Cold weight streaming at the native 36 MiB QKV bank peaked at 3.471 TB/s on H200 even with no compute, so a QKV
  kernel cannot be budgeted at the 80%-of-peak large-transfer rate (littles-law-bytes-in-flight-weight-streaming).
- The 64-column warpgroup variant cut total L2 sectors (2.267M -> 2.012M at M16) yet was slower on every pair; it
  also changed the tensor instruction and added a four-way DSMEM join, so the measurement could not isolate a cause.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [flashinfer.gemm.tinygemm_bf16 - FlashInfer 0.7.6.post1 documentation](<https://docs.flashinfer.ai/generated/flashinfer.gemm.tinygemm_bf16.html>)
- [NathenFernandes/muse-bf16-proj](<https://github.com/NathenFernandes/muse-bf16-proj>)
- [perf(cake_tinygemm2_wgmma): sm_90a wgmma programs for tinygemm_bf16, bit-identical to csrc/tinygemm2.cu](<https://github.com/flashinfer-ai/flashinfer/pull/8201>)
- [perf(cake_tinygemm2_wgmma): paced ring fill for the sm_90a eight-stage cluster programs](<https://github.com/flashinfer-ai/flashinfer/pull/8377>)

## Related techniques

- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<./activation-tma-multicast-cluster.md>)
- [L2 activation re-read model for m128/256 projection tiles](<./l2-x-reread-model-skinny-gemm.md>)
- [Query cluster occupancy before choosing cluster layouts](<../low-level-gpu/cluster-occupancy-query.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)

<!-- END GENERATED REFERENCES -->
