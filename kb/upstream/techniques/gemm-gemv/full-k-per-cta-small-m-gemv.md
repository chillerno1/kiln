---
id: full-k-per-cta-small-m-gemv
name: Full-K-per-CTA small-M GEMV with warp split-K smem reduce and dedicated loader warps
  (tinygemm2 pattern)
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: For 1-32 tokens, give each CTA a block of weight rows over the whole K so there is no
  cross-CTA combine; split K across 4 compute warps that reduce once in shared memory, and let
  separate loader warps keep about 128 KB of weight TMA in flight per SM, issued before the PDL
  wait, while the activation arrives one ring stage at a time beside the weights.
hardware:
  - H200 SXM (sm_90a)
  - H100 (sm_90a)
  - GB300 (published numbers only)
hardware_features:
  - TMA 2D boxes with 128B swizzle
  - cp.async.bulk
  - mbarrier rings
  - mma.sync m16n8k16 BF16
  - ldmatrix
  - warp specialization
  - PDL griddepcontrol
  - createpolicy L2::evict_first
model_features:
  - dense BF16 projections at decode/verify widths 1-32 (qkv_gate 2304 x 8192, o, pooler 4096 x
    8192, unpooler)
  - lossless 12-bit coded BF16 weights
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
bottleneck: latency/launch
related:
  - swap-ab-mma-sync-tiny-token-tiles
  - pdl-weight-preload-before-wait
  - pdl-trigger-wait-placement
  - littles-law-bytes-in-flight-weight-streaming
  - cp-async-weight-staging-bytes-in-flight
  - lossless-12bit-coded-bf16-gemv
  - coded-weight-exception-correction
  - l2-x-reread-model-skinny-gemm
  - cluster-split-k-skinny-bf16-gemm
  - stream-k-and-tile-stealing
  - warp-per-row-full-k-skinny-gemv
  - exact-fp32-router-ffma-tiny-m
  - decode-gemv-split-k-sizing
  - per-shape-dense-projection-partitioning
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-28
    result: "H200: gemv_xs pooler m1-m8 16.16-18.40 -> 15.73-17.20 us (-2.6 to -7.9%), 720/720 gate; sk2
      parallel startup inits -1.65 us at verify-1 (-1.9%, about -0.25% of the score); a 14-variant
      sk2 config sweep found nothing over 1 us"
  - project: muse-kernel
    status: experimental
    date: 2026-10-23
    result: "H200: pooler m8 18.83 -> 17.79 us (-5.5%) but m32 21.02 -> 29.76 and qkv m32 14.85 -> 38.32
      us; single-producer 2D TMA m32 31.5-32.7 vs SGLang 23.3"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: 1D bulk mainloop 22.21 vs 22.24 us with 2D TMA (killed at the 21 us line); stream-K ceiling
      <= 0.6 us vs a 1.5-4 us fix-up tail
  - project: muse-serving
    status: planned
    date: 2026-11-18
    result: Not built; extrapolated tinygemm2 11-13 us at M=16 on the qkv shape vs measured OKC sk2 9-10 us
lineage:
  origin: "NVIDIA TensorRT-LLM tinygemm2 (PR #7916) and its relatives: FlashInfer
    dense_bf16_gemm_warp_splitk and tinygemm_bf16, vLLM / TRT-LLM dsv3 fused_a_gemm, SGLang
    hopper_bf16_gemv. On the Muse board the sk2 route came from vjeux's public OKC file and
    AshishKumar4's sk2.cu, with chenwainuo's r6 as the 12-bit codec origin. gemv_xs, the xr path and
    the skeleton measurements are the project's team's (Dev 1, Dev 2)."
  credit:
    - NVIDIA TensorRT-LLM
    - FlashInfer
    - vLLM
    - SGLang
    - vjeux (Christopher Chedeau)
    - AshishKumar4
    - chenwainuo
    - alygg77 team
    - the project's Muse team (Dev 1, Dev 2, Dev A, Dev B)
  confidence: high
  source_urls:
    - https://docs.flashinfer.ai/generated/flashinfer.gemm.tinygemm_bf16.html
    - https://github.com/AshishKumar4/open-kernel-challenge/blob/103ca7b/kernels/decode_layer_src/src/sk2.cu#L253-L257
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/sgl-project/sglang/pull/45876
    - https://github.com/vjeux/okc-2026
    - https://github.com/vllm-project/vllm/pull/54524
---

## What it does

A BF16 projection at 1-32 tokens is a weight stream with a little math. On H200 the qkv shape (2304 x 8192, 37.7
MB) has a floor of about 8.6 us plus a 1.0-1.6 us ramp, yet cuBLAS takes about 15 us at M = 16 / 32. The difference
is fixed cost: a split-K combine (a second kernel or a cross-CTA reduce through global memory), a prologue that
waits for the whole activation before the first multiply, and too few bytes in flight at the start.

The production small-M kernels (TensorRT-LLM tinygemm2, FlashInfer's warp split-K, vLLM's fused_a_gemm, SGLang's
Hopper GEMV) all solve it the same way:

1. **No cross-CTA combine.** Each CTA owns a block of weight rows (16 in tinygemm2) over the full K. K is split
   across 4 compute warps inside the CTA, which reduce once through shared memory.
2. **Loader warps never compute.** Dedicated warps issue weight TMA (or cp.async) into a deep ring (16 stages,
   about 128 KB per CTA), and the compute warps never issue weight loads.
3. **The activation never gates the weight stream.** Weight loaders start before `griddepcontrol.wait`; a separate
   warp loads x one ring stage at a time, in the same slot as that stage's weights, so the first MMA waits only for
   stage 0's x (1-2 KB), not the CTA's whole K range.

The research pass for Dev 2 called the first point "the difference from our killed direct path", which had one
warp per row tile streaming its own long K with the compute warps issuing loads.

## How it works

**tinygemm2 (TensorRT-LLM `cpp/tensorrt_llm/kernels/tinygemm2/`, read at d7ec516):**

- Tiles: TILE_M = 16 weight rows, TILE_N = 8 tokens, TILE_K = 64, 16 stages, STAGE_UNROLL = 4. Grid =
  `(N / 16, ceil(m / 8))`, 384 threads, 1 CTA per SM. TMA 2D boxes 64 x 16 (W) and 64 x 8 (x), 128B swizzle,
  `L2_PROMOTION_NONE`. Swap-AB: weights are the 16-row M side of the MMA, tokens the n8 side.
- Warps 0-3 compute: `ldmatrix.x4` (W) + `ldmatrix.x2` (x) + `mma.sync.m16n8k16` per k16, each warp taking every
  4th k-chunk.
- Warps 4-7 issue weight TMA (one elected lane each, warp `w` owning stages `w % 4 + 4i`); warps 8-11 issue
  activation TMA into the same stage index. Only the activation warps call `cudaGridDependencySynchronize()`, so the
  weight warps fill all 16 x 4 x 2 KB = 128 KB of stages at once.
- Combine: the 4 compute warps write float4 partials to a reduction buffer, `__syncthreads`, warp 0 sums and stores.
- PDL trigger: thread 0 calls `cudaTriggerProgrammaticLaunchCompletion()` after the reduction barrier.

**FlashInfer `dense_bf16_gemm_warp_splitk`** (used by SGLang PR [#45876](<https://github.com/sgl-project/sglang/pull/45876>)) uses cp.async loader warps (2 for W, 1-2 for
x), 4 compute warps each holding a K-split partial, a padded smem "mailbox" reduction, output tiles of 16 / 32 rows,
token tiles 8 / 16 / 32, K tiles 128 / 256, up to 16 stages. Two fixed-cost details: weight tile 0 is issued before
the mbarrier init and the CTA barrier so its DRAM latency overlaps setup, and weights are loaded with
`createpolicy.fractional.L2::evict_first` so the activation rows every CTA re-reads stay in L2.

**vLLM / TRT-LLM `fused_a_gemm`** (DeepSeek-V3 min-latency): swap-AB, warps 0-1 load W with `cp.async.cg ... L2::128B`
without waiting, warps 2-3 load x and call the grid-dependency sync, 4 MMA warps split K, stages =
`min(K / tile_k, 192 KB / stage size)`, built for N = 2112 so 132 CTAs = one per SM.

**sk2 on the Muse board (vjeux route; AshishKumar4's sk2.cu).** Weights feed mma.sync with tokens on N, each CTA owns a
row block over the whole K with no cross-CTA reduce (96 CTAs for N = 2304), a 4-6 stage TMA ring, 2 weight stages
issued before `griddepcontrol.wait`, and lossless 12-bit packed weights (qkv 37.7 MB BF16 -> 28.3 MB). the project's board
file used sk2 for pooler / qkv / unpooler at m32 and o / qkv at m16.

**the project's gemv_xs (Dev 1 / Dev 2, pooler m1-m8).** KC = 1 (full K per CTA); a CTA holds R row tiles of the 12-bit coded
pooler; 4R compute warps each take CHW consecutive 64-column steps of every 4 x CHW x 64-column stage; one producer
warp issues the weight bulk copies and one x window per stage by per-lane 16 B cp.async; NSTG stages; one CTA-wide
empty barrier per stage counts every compute warp. The epilogue is a 4-way smem K reduce, coded-weight exceptions
from global x, and BF16 writes. The xr integration plan describes the same contract in the coded GEMV: stage = 256
columns, x ring row-major loaded by a producer warp (one warp instruction per 512 B row slice), weights as R bulk
copies of 4 x 1536 B per stage from the existing packing, exceptions patched into the A fragments (TRAILER) so the
epilogue stays small.

**The skeleton that justified it (mcast_skel.cu, no math, pooler 12-bit weights 50.8 MB, KC1, 32 stages of 256
columns, 4 stages in flight, graph replay after a read flush):**

| variant (m32 unless noted) | stream-only time |
|---|---|
| x tile contiguous, 1 bulk copy per stage | 13.06 / 13.02 us (69 MB of x re-read from L2 cost almost nothing: W + x at 9.2 TB/s) |
| x as 4 bulk copies (4 KB) / weights as 8 copies (1.5 KB) | 12.99 / 13.31 us |
| x as 32 bulk copies of 512 B (one per row of a row-major x) | 36.19 us (about 22 ns per 512 B bulk copy per SM) |
| x row-major via per-lane 16 B cp.async | 13.12 (m32) / 12.61 (m16) / 12.90 (m8) us: flat in m |
| cluster multicast C2 / C4 / C8 with a cluster-wide empty barrier | 33.5 / 43.3 / 64.6 us (killed) |

## Why it fits the hardware and the model

At m <= 32 the math is tiny and the kernel time is the weight stream plus fixed costs. H200 needs roughly 32-48 KB
in flight per SM to approach its read bandwidth: the OKC teams' ring benchmark (132 CTAs) measured 1.82 TB/s at 8 KB
per SM, 4.28 at 32 KB, 4.58 at 48 KB, 4.61 maximum, and a single issuing thread per CTA stalled at 3.75 TB/s with 8 KB
slots while 264 CTAs with the same bytes reached 4.57. Dedicated loader warps with a deep ring reach that from the
first cycle. Keeping K inside one CTA means N / 16 row tiles must be at least about 132 to fill the GPU (256-512
CTAs for pooler / unpooler / o, 144 for qkv), which holds for these shapes. The activation is small and hot, so
re-reading it per CTA from L2 is nearly free if it is fetched as large bulk copies or coalesced cp.async, not as
many sub-KB copies.

It stops working when the tokens make the MMA issue rate the limit: at m16 / m32 with mma.sync the per-step cost is
4 x MT HMMA plus MT x-fragment LDS per warp, and gemv_xs's 8 compute warps became issue-bound.

## Results

Published numbers (not ours): SGLang [#45876](<https://github.com/sgl-project/sglang/pull/45876>) on GB300, CUDA graphs, cold L2: (1280, 8192) m8 9.82 us cuBLAS -> 4.82;
(2560, 8192) m8 8.70 (split-K) -> 7.41; (2048, 8192) m8 9.66 -> 5.95. vLLM [#54524](<https://github.com/vllm-project/vllm/pull/54524>) (GB300) fused_a_gemm 1536 x 7168:
7.97 vs 10.93 us cuBLAS. No H100 / H200 timing for tinygemm2 was found. OKC measured on H200: sk2 qkv 9.76 us
effective at 1 token and 11 us at 32 tokens (AshishKumar4); chenwainuo r6 qkv 11.2 us at M = 16 and 14.2 at M = 32,
pooler (67 MB) 14.3 / 16.9 us vs cuBLAS about 21-22 us (about 3.1 TB/s).

the project's team, H200, judge harness unless noted:

| work | case | result |
|---|---|---|
| gemv_xs (§19, CHW 2, NS 3-4) | pooler m1 / m8 / m16 / m32 | 16.64 -> 16.26, 18.83 -> 17.79 (-5.5%), 20.38 -> 20.72, 21.02 -> 29.76 us |
| gemv_xs | qkv m16 / m32 | 13.97 -> 20.80, 14.85 -> 38.32 us (lost) |
| gemv_xs as pooler m1-m8 plan option (kept) | pooler m1-m8 | 16.16-18.40 -> 15.73-17.20 us (-2.6 to -7.9%), gate_exc 720/720 |
| first gemv_xs (CHW 1, one step per warp per stage) | all shapes | 21-33 us: one dependent decode + MMA chain per barrier |
| xs.py single-producer 2D TMA (xr) | m32 | 31.5-32.7 us vs SGLang 23.3; 17-33 1D bulk copies of x rows per stage ran 64-190 us (time proportional to copy count) |
| sk2fix V2+V3+V4 (2026-10-28) | verify-1 case 6 | -1.65 us (-1.9%), about -0.25% of the score; parallel startup inits survived, sleep waits neutral |
| Attempt D (14 sk2 config variants: qkv8 R16, WSK2 / UPW4, ring208 NS8, o8 R64 / R16, o8h -> o32h) | decode 1-32 | best -0.77 us; picks stand: qkv8_r176, qkv16_r176, qkv32_r208, o8h_r88, o32h_r100, pooler32_r144 |
| sk2 packed-W 1D bulk TMA at m128 ([revision omitted]) | mainloop | 22.21 vs 22.24 us with 2D TMA; W stream alone 19.74 (2D 20.19); killed at the 21 us line |

The census behind sk2fix put the sk2 projections (qkv / o / pooler / unpooler) at 27.6 us over the 4.2 TB/s floor at
decode 1, with feed-ahead and issue shares of 15-26%.

## Tradeoffs and pitfalls

- **PDL trigger placement.** TensorRT-LLM PR #10619 moved tinygemm2's trigger from right after the wait to after the
  reduction barrier because the early trigger gave wrong results.
- **Prefetch before the wait can hide nothing.** The Muse judge replays `kernel_fn` as its own CUDA graph after an L2
  flush, so the first kernel's `griddepcontrol.wait` returns at once; weight-before-wait pays only between kernels
  inside one graph and in serving. OKC measured: 2 weight stages before the wait is the shipped setting; 6 stages lost
  (layer 0.987-0.997) by competing with the previous kernel's stream; prefetching a GEMV's whole weight share into L2
  before the wait lost (0.949). The kernel boundary cost 0.51 us with PDL vs 0.77 us without.
- **Input-ready wait.** Dev 2's ~3.5 us input-ready wait fits x requests queued behind about 13 MB of weight requests
  already in flight (132 SMs x about 100 KB, about 3.4 us to drain at 3.9 TB/s). The fix is to issue x first or per
  stage, not more prefetch.
- **Copy granularity.** Bulk / TMA copies under about 1.5 KB cost about 22 ns each per SM; per-row 512 B x copies
  made xs.py 27.3 us. Use one bulk copy per stage or per-lane cp.async for x.
- **Single producer is the limit at larger m.** In gemv_xs the single-producer ring limits, and growth with m is
  mma.sync issue. The flat-in-m result of the no-math skeleton did not survive real compute (LESSONS 23); a wgmma
  rebuild (decode on one warpgroup serialized with its wgmma issue) lost at 37-42 us, so pooler m16 / m32 stayed on
  other routes.
- **x re-read traffic at M = 32.** Re-reading x per 16-row tile makes L2 -> SM traffic 2.67x the weight bytes (103 MB
  in 14.1 us); register-load rings top out at about 3.3 TB/s; split-K partials via `red.global` reach only 2.5 TB/s.
- **More CTAs do not help.** alygg77's stream-K / SM-fill test for the sk2 qkv GEMV at T 16 / 32 (premise: 36 SMs
  idle) found the same 1,536 CTA-stages end after 10.8-11.4 us on 96 CTAs and 10.7-10.8 on 128; the stream-K ceiling
  was at most 0.6 us against a measured fix-up tail of 1.5-4 us.
- **Census overstates.** Stall-sampling shares overstate removable in-chain time because PDL overlap and graph replay
  hide startup.
- **Tile count at M = 32.** Each tinygemm2 CTA covers 8 tokens, so N = 2304 at M = 32 launches 576 CTAs in 4.4
  waves.
- **Portability.** Newer SGLang / FlashInfer skinny-GEMM fast paths (TGV, CuTe DSL low-M, #46468, #43703, #49139) are
  SM100+ only; FlashInfer's tinygemm_bf16 dispatches to generated wgmma variants on SM90 (N = 2304, K = 8192 at M =
  16-48), reported only as >= 3% faster than reference on H100. Related designs the literature pass also logged:
  SGLang's sm90 tiny_gemm (mma.sync, K split across a cluster and reduced through DSMEM), SGLang's MI355X
  bf16_splitk_gemm (FP32 split-K partials handed to the next kernel's epilogue, removing splitKreduce), CUTLASS's sm90
  stream-K scheduler (in-kernel reduce, sm90_tile_scheduler_stream_k.hpp:405-470); DeepGEMM's sm90 BF16 path has no
  swap-AB and no split-K, Mirage's swap-AB asserts batch <= 16, and vLLM's wvSplitK is ROCm-only at batch <= 4.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [flashinfer.gemm.tinygemm_bf16 - FlashInfer 0.7.6.post1 documentation](<https://docs.flashinfer.ai/generated/flashinfer.gemm.tinygemm_bf16.html>)
- [AshishKumar4/open-kernel-challenge](<https://github.com/AshishKumar4/open-kernel-challenge/blob/103ca7b/kernels/decode_layer_src/src/sk2.cu#L253-L257>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [\[Perf\] DFLASH: route draft bf16 GEMMs through tuned dispatch on GB300](<https://github.com/sgl-project/sglang/pull/45876>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [\[Kernel\] Make FlashInfer CuTeDSL the default unquantized BF16 GEMM and drop skinny-GEMM dispatch](<https://github.com/vllm-project/vllm/pull/54524>)

## Related techniques

- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)
- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<./lossless-12bit-coded-bf16-gemv.md>)
- [Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue](<./coded-weight-exception-correction.md>)
- [L2 activation re-read model for m128/256 projection tiles](<./l2-x-reread-model-skinny-gemm.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<./cluster-split-k-skinny-bf16-gemm.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<./stream-k-and-tile-stealing.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<./warp-per-row-full-k-skinny-gemv.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<./exact-fp32-router-ffma-tiny-m.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Hand-partitioned per-shape dense decode projection kernels (row blocks x K thirds, token/row owners)](<./per-shape-dense-projection-partitioning.md>)

<!-- END GENERATED REFERENCES -->
