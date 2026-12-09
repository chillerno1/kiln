---
id: exact-fp32-router-ffma-tiny-m
name: FP32 CUDA-core FFMA router GEMV for tiny batches
category: gemm-gemv
secondary_categories:
  - moe
  - numerics
  - model-specific
summary: "For 1-8 tokens, compute the FP32 MoE router exactly on CUDA cores: each CTA owns one (or a
  few) expert rows over the full K, every thread issues all its FP32 weight loads before any FMA, x
  is read from L2, and a warp-shuffle + shared-memory reduce ends the kernel with no cross-CTA
  combine; this replaces cuBLAS sgemm + split-K reduce or a TF32 F.linear."
hardware:
  - H200 SXM (sm_90a)
  - 8x H200 NVLink node
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - FP32 FFMA
  - float4 / ld.global.nc.L1::no_allocate streaming loads
  - warp shuffle reduction
  - PDL (griddepcontrol)
  - CUDA streams
model_features:
  - FP32 router 256 experts x 8192 hidden (Muse Spark)
  - 384-expert router 384 x 5120 (DeepSeek-V4.1-Flash)
  - sigmoid / sqrt-softplus + bias top-k routing
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - exact-fp32-router-bf16-hi-lo-split
  - full-k-per-cta-small-m-gemv
  - warp-per-row-full-k-skinny-gemv
  - token-count-kernel-dispatch
  - fused-router-topk-publish
  - side-stream-graph-branches
  - pdl-trigger-wait-placement
  - cuda-core-route-gemv-small-t-moe
  - tensor-cores-win-exact-gemv
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200, pod judge-like: router m1 / m2 / m4 5.34 / 5.15 / 6.21 us vs gemv12 7.62 / 8.00 /
      8.06; v19 board geomean 1.1841 -> 1.1932 (+0.77%); decode_layer v35 +0.7%"
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: "8x H200: -10 us per layer, -0.62 ms per 1-user decode cycle vs stock TF32 F.linear"
  - project: volta
    status: default
    date: 2026-10-21
    result: "8x V100: part of a fixed-cost batch that took 64 sessions from 58.7 to 52.7 ms/step; not
      measured alone"
lineage:
  origin: vLLM's csrc/fp32_router_gemm.cu, a Muse-Spark-specific exact-FP32 router GEMM (E=256,
    H=8192, 'MuseSpark1x' comment); the project's router_ffma copies its structure, written fresh.
    SGLang v0.5.23 ships its own exact-FP32 router_gemm for T <= 8 that stock never calls. Volta's
    vrouter is original to that project.
  credit:
    - vLLM project
    - SGLang project
    - the project's Muse team (Dev 2 for router_ffma; dev-a for the serving glue)
    - project contributors (Volta Main session)
  confidence: high
  source_urls:
    - https://github.com/vllm-project/vllm
---

## What it does

At 1-8 decode tokens a 256 x 8192 FP32 router is a tiny GEMV: 8.4 MB of weights and at most 34 MFLOP. It should
take a little over the time to stream its bytes (about 2.2 us at 3.9 TB/s on H200), but generic paths spend far
more on fixed costs. On the Muse board, the project's v18 path (the coded gemv12 kernel with a cluster split-K) took 7.5 us
at m1 and 8.5 us at m8, most of it an epilogue (cluster reduce, exceptions, writes). In SGLang serving, the stock
router fell to a TF32 `F.linear`, which was slower than the pooler GEMM it runs beside and also less precise.

The fix is a kernel built for the shape: full K per CTA so there is nothing to combine across CTAs, FP32 weights
on plain FFMA so the result is exact without the hi/lo BF16 split, and all weight loads issued up front so the CTA
keeps its whole share of bytes in flight from the first cycle.

## How it works

the project's `router_ffma` (bf16proj/router_ffma.py, structure from vLLM's fp32_router_gemm.cu):

- **Grid and ownership.** A CTA owns R full expert rows over all of K = 8192. Grid = 256 / R CTAs, 256 threads.
  At R = 1 there are 256 CTAs, about two per SM on H200's 132 SMs.
- **Loads up front.** Thread t owns float4 columns `f = i * 256 + t` for i = 0..7 of each of its R rows, so each
  thread holds 8 x R float4 (32 x R FP32 weights) in registers. All of them are issued before any FMA, with
  `ld.global.nc.L1::no_allocate.v4.f32` (read-only, do not pollute L1).
- **Activation.** x is `[m, 8192]` BF16, read from global through L1 (`__ldg` of a uint2 = 4 BF16), expanded to
  FP32 with shifts (`x << 16`, `x & 0xFFFF0000`). Every CTA re-reads x from L2, so x traffic is
  `(256 / R) x m x 16 KB`: 4 MB at m1 with R = 1, 8-16 MB at m8 with R = 2-4.
- **Math.** `acc[R][M]` in registers, FFMA over the 32 weights per row per token.
- **Reduce.** A warp butterfly (`__shfl_xor_sync`) per accumulator, lane 0 writes to `red[8 warps][R x M]` in
  shared memory, then R x M threads sum the 8 warp partials and write FP32 logits. No atomics, no workspace.
- **Templating.** M is a template bound (1, 4, 8) so the accumulator array is static; m <= M is checked at
  runtime.

vLLM's original differs in details: 128 threads x one expert per block (256 CTAs), two float4 of FP32 weights per
thread per k-iteration, activation from global (L1-cached), warp butterfly then smem combine. It calls
`cudaGridDependencySynchronize()` and then immediately `cudaTriggerProgrammaticLaunchCompletion()`, with a comment
that a consumer reading none of its outputs can fully overlap its body. Its own comment says the 8 MB weight makes
the shape FFMA-bound past m≈10, so it is a small-m kernel only.

SGLang v0.5.23's `muse_spark_router_gemm` (FP32, T <= 8, split-K 32, N tile 64, tuned on B300 at 6.8 us for T=8 by
its own comment) is a different design with a K split; it is registered as `gemm.muse_spark_router_gemm` and
CUDA-generic, but `MuseSpark1xRouter.forward` on Hopper never calls it.

Volta's `vrouter` (V100, DeepSeek-V4.1's 384 x 5120 router) is a CUDA-core FP32 kernel with a K split instead:
grid (E / 32, K / 256), each warp owns 4 expert rows and holds 8 weights per lane per row (one 256-wide K chunk) in
registers; tokens are processed 32 at a time from a shared-memory x tile (the token loop in groups of 32 came in cc1acbf, when
TMAX rose to 64 for verify steps and prefill chunks); results go out by `atomicAdd`, or, in the
deterministic head-parallel mode (`zst`), as per-chunk stores summed in fixed order. `vrouter_topk` fuses the chunk
sum and the top-k selection into the last block to arrive (atomic ticket) for T <= 8. It accepts BF16 router
weights too (`wbf`): the checkpoint's router is BF16, so the same values stream in half the bytes.

## Why it fits the hardware and the model

The router is the one FP32 matrix in an otherwise BF16 / NVFP4 layer, and the rules (or near-tied top-k) require
exact logits. At m <= 4-8 the FFMA count is small (H200 does about 67 TFLOP/s FP32, so 34 MFLOP is about 0.5 us)
and the kernel is load-latency and fixed-cost bound. Owning full K per CTA removes the combine that dominated the
old path's epilogue, and front-loading 32 weights per thread gives enough bytes in flight per SM without a ring.

It stops paying once FFMA throughput or the x re-read binds. At m8, router_ffma's best (R = 4) was 9.31 us vs 8.54
for the old path, because each CTA re-reads x; above that the hi/lo BF16 split on tensor cores wins
([exact-fp32-router-bf16-hi-lo-split](exact-fp32-router-bf16-hi-lo-split.md)).

## Results

| project | hardware | case | before -> after |
|---|---|---|---|
| muse-kernel router_ffma R=1 | H200, graph replay after L2 flush, judge-like | router m1 / m2 / m4 | gemv12 7.62 / 8.00 / 8.06 -> 5.34 / 5.15 / 6.21 us |
| muse-kernel v19 (= v18 + router_ffma for m <= 4) | H200, muse_bf16_proj board | router m1 and board | 7.58 -> 5.33 us; geomean 1.1841 -> 1.1932 (+0.77%), 0 nearby failures |
| muse-kernel router_ffma at m8 | H200 | best R = 4 | 9.31 vs 8.54 us for gemv12: lost |
| muse-kernel decode_layer v32b / v33b | H200, muse_decode_layer | router_ffma m <= 4 on the side stream | v32b (ffma m <= 4, Triton at m8) 1.894 / 1.898 vs v30 1.881 / 1.883 (+0.8%; decode 1 sliding 92.0 -> 87.6-88.2 us); v33b 1.904 / 1.898 vs v31 1.889 / 1.887 (+0.7%) |
| muse-kernel decode_layer v35 | H200 | router_ffma<8> at 5-8 tokens | 1.910 / 1.910 -> 1.923 / 1.925 (+0.7%, predicted ~+0.6%); verify 1 -4.5 / -5.3 us |
| muse-kernel later board | H200 judge | router m1 | 2.5 us via `rgemv` or the lossless `iv_router24` path |
| muse-serving router_gemm (deva-glue2) | 8x H200, SGLang v0.5.23 | T <= 8 | -10 us per layer, -0.62 ms per 1-user cycle; same top-8 ids in tests |
| volta vrouter | 8x V100-SXM2 | batch of fixed-cost cuts ([revision omitted]) | 64 sessions 58.7 -> 52.7 ms/step (19.0 tok/s per session); 256 sessions 2,472 tok/s; KL 0.126 |

The budget Dev 2 wrote before building router_ffma was 8.4 MB at about 4.6 TB/s plus a 2.6 us fixed term, about
5.7 us judge-like, with a kill line at m1 > 6.5 us or m8 > 7.5 us; m1 landed at 5.34 (kept), m8 at 9.31 (dropped for
m8). The research pass had estimated vLLM's design could reach about 3-4 us at m1/m8; the later 2.5 us at m1 came
from other routes (`rgemv`, `iv_router24`), and forcing router m1 to `rgemv` in a later file changed nothing because
prepare already picked the faster of the two.

Rejected or limited:

- **router_ffma at m8** lost to the existing kernel (x re-read per CTA); router_mma at m8 also gained nothing inside
  the layer (v32a vs v32b), so m8 stayed on the Triton router until router_ffma<8> in v35.
- **Exact router at up to 32 rows in serving** (the same router_gemm stretched past 8 rows) was 15-16 us per layer
  slower, because its split layout is sized for 8 rows; above 8 rows the serving stack uses the hi/lo one-GEMM path.
- **o_skinny** (the same FFMA, no-combine idea applied to the o projection at m <= 8: 128 CTAs x 8 warps x 8 full-K
  rows, x in smem) was killed: m1 7.42 vs 7.52 us, but m8 19.4 vs 7.5 us, because FFMA over 8 tokens on a 16 MB
  BF16 matrix is far too slow. The FFMA path only works for the small FP32 router.

## Tradeoffs and pitfalls

- **Small m only.** Past about 4-8 tokens FFMA throughput and the per-CTA x re-read bind. Dispatch by token count
  and hand larger m to tensor cores.
- **Precision rule.** SGLang's reference runs the router as FP32 `F.linear` on an FP32 input up to 8 tokens. The FFMA
  kernel gives FP32 weights x activation exactly, which is "higher precision than stock" (stock forced TF32), and
  that is allowed; feeding it a BF16-rounded activation at T <= 8 was counted as not following the reference by
  alygg77 (see the hi/lo page for the cost).
- **PDL trigger at entry is only safe for a consumer that does not read the router output.** vLLM triggers
  dependents right after the wait for that reason; TensorRT-LLM's tinygemm2 had to move its trigger after the
  reduction because an early trigger gave wrong results.
- **Side-stream placement decides whether it matters.** In decode_layer the router runs beside the pooler; at the
  all-shape mean it was hidden (v19), but at 1-token shapes the router chain was on the critical path (v30
  timelines: router 325.0-336.2 us, MoE started about 5 us late). In serving, the pooler split could show about zero
  at 1 user unless the router went first, because the layer would still wait on the router.
- **Timing method.** router_ffma was timed as CUDA graph replays after an L2 flush (a 256 MB `torch.sum` over a
  scratch tensor), paired and rotated order, reported minus an empty graph; numbers in this page are on that basis.
- **Volta: atomics vs determinism.** vrouter's `atomicAdd` path is not run-to-run deterministic; the `zst` mode
  stores per-chunk partials and sums them in order (in `vrouter_topk`, inside the last block) to keep logits stable.
  The fused kernel's shared memory was made dynamic (3 KB at one token instead of 32 KB static) so the shared
  expert's blocks fit beside it on the side stream.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)

## Related techniques

- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<./exact-fp32-router-bf16-hi-lo-split.md>)
- [Full-K-per-CTA small-M GEMV with warp split-K smem reduce and dedicated loader warps (tinygemm2 pattern)](<./full-k-per-cta-small-m-gemv.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<./warp-per-row-full-k-skinny-gemv.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [CUDA-core route-wise GEMVs for tiny-T 4-bit MoE (FlashInfer Frost)](<../moe/cuda-core-route-gemv-small-t-moe.md>)
- [Tensor cores beat CUDA-core GEMV at every M>=1 when the result must be exact](<./tensor-cores-win-exact-gemv.md>)

<!-- END GENERATED REFERENCES -->
