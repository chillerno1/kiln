---
id: decode-small-kernel-fusion-sweep
name: Profile-driven fusion of small decode glue kernels
category: launch-fusion
secondary_categories:
  - methodology
  - model-specific
summary: Walk an nsys profile of one decode step and fold each tiny serial kernel (norms, RoPE,
  hyper-connection mixes, router top-k, copies, conv, aux GEMVs, quant preps) into a neighbor or a
  side stream without changing the arithmetic, cutting launches per layer; includes the
  counter-finding that adding work to a tuned latency-bound neighbor can lose more than the launch
  it removes.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - 8x H200 SXM
  - V100-SXM2-32GB (sm_70)
  - MI325X (gfx942)
  - i7-12700K AVX-VNNI
hardware_features:
  - multiple CUDA streams
  - CUDA graphs
  - warp-level top-k
  - last-block-finishes ticket tails
  - fence.proxy.async
  - named barriers
  - CUDA driver API on preallocated buffers
model_features:
  - hyper-connections (hc_pre / hc_post / Sinkhorn mixes)
  - MoE router top-k + shared expert gate
  - Gated DeltaNet conv1d + L2 norm
  - RMSNorm between GEMMs
  - RoPE
  - FP8/Q8 activation quant preps
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - fused-residual-add-rmsnorm
  - cluster-dsmem-boundary-norm
  - deferred-rmsnorm-into-consumer-gemm
  - fused-router-topk-publish
  - hyper-connection-fusion
  - gdn-causal-conv1d-silu-fused
  - producer-epilogue-activation-quant
  - fused-projections-shared-input
  - fused-gate-up-swiglu
  - fused-qk-norm-rope-kv-store
  - side-stream-graph-branches
  - last-arriver-split-merge-ticket
  - amd-wvsplitk-gemv-decode-lessons
  - hipblaslt-tuning-override-table
  - nsys-graph-node-hotspot-ranking
  - host-launch-bound-diagnosis
  - cuda-graph-per-decode-step-shape
  - pdl-trigger-wait-placement
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: step K fusions 33.9 -> 35.05 tok/s (+3.4%) exact on 3090 + CPU experts; whole integrate
      branch 33.86 -> 37.03 tok/s teacher-forced decode (+9.4%)
  - project: volta
    status: default
    date: 2026-10-22
    result: ~13 fewer launches per layer; one session DP 20.9 -> 20.1 ms, HP 18.1 -> 17.2 ms (58 tok/s);
      64 sessions 49.2 -> 47.4 ms (1,349 tok/s), 8x V100
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: ~2,500 -> ~200 launches per token; Qwen3.5-2B at 64 in flight 282 -> 5,554 tok/s on RTX
      5090; MI325X GEMV fusions 5-27% slower (rejected)
  - project: q4x
    status: default
    date: 2026-12-04
    result: part of the v0.1.0 pass that took verify from 20.8 to 13.75 ms on 2x RTX 3090
  - project: qfnx
    status: planned
    date: 2026-12-08
    result: unmeasured (verify-batch fusion ideas recorded from Maya, decodrs and Dangerous-Strata commits)
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: 0 of 4 fusions of full-row reductions into tuned neighbors paid on H200 (x0.75 to x0.95);
      only fixing the launch with PDL (v67) did
  - project: muse-serving
    status: planned
    date: unknown
    result: estimated ~20 ms per 502.8 ms 16K prefill chunk (~4%) on 8x H200 from six fusion candidates;
      not built
  - project: other:project-maya
    status: default
    date: 2026-10-27
    result: "external: wq_a/wkv/compressor wkv/wgate in one launch, 16 wo_a slices in one call, optional
      batching of the few hundred ~2 us int8 quant jobs per token (MAYA_DS4_Q8_BATCH)"
lineage:
  origin: Mostly original to the project's projects (each sweep driven by its own nsys profile); q4x's
    fusions came from @superalesha's Strata qwen4-opt flags (QFUSE / Q8_INPLACE / LFUSE); qfnx's
    planned list from Project Maya (mw00 / @PeasantSmith), decodrs (lingster) and Dangerous-Strata
    (persano)
  credit:
    - DSX Dev 1 (small-kernels branch)
    - project contributors (Volta Main session; pocket-engine sessions)
    - Muse decode_layer lane (Dev 5, Dev A, Dev B)
    - "@superalesha (Alexey Fateev, alesha-pro/Strata)"
    - "@PeasantSmith (mw00, Project Maya)"
    - lingster (decodrs)
    - persano (Dangerous-Strata)
  confidence: high
  source_urls:
    - https://github.com/alesha-pro/Strata
    - https://github.com/mw00/project-maya
    - https://raw.githubusercontent.com/lingster/decodrs/main/README.md
    - https://x.com/superalesha/status/2128735068805812656
---

## What it does

After the big GEMVs and attention are tuned, a decode step is left with dozens of tiny kernels per layer: norms,
RoPE, residual mixes, router top-k, quantization preps, copies. Each is microseconds of work but carries a launch
(or a graph node) and a serial dependency, and together they can be a large share of the step. The sweep is a
method, used in most of the project's engines: profile one decode step with nsys, list every small kernel on the critical
path, and fold each into a neighbor that already reads or writes the same data, or move it to a side stream, while
keeping the arithmetic (and summation order) identical so the change can be checked bit for bit.

The Muse kernel team's results are the important counterweight: when the neighbor is a tuned latency-bound kernel,
the work added to it can cost more than the 1.4-1.7 us dependency point removed.

## How it works

**1. Profile and price.** Take an nsys trace of steady-state decode and account for the GPU's idle time. dsx's window
25 trace on the 3090 box: 26.9 ms per token, GPU0 busy 19.5 ms and idle 7.6 ms, of which ~3.9 ms waited for CPU
experts, 1.4 ms was ~1,630 launch gaps under 3 us, and 0.65 ms was between tokens. pocket-engine's trace of the
Candle engine showed ~2,500 kernels per generated token (`bmul_f32`, `cast_bf16_f32`, `badd_f32`, `ucopy`
dominating; GEMMs only ~25% of GPU time) plus 1.7M `cuMemAllocAsync/Free` and 3.4M `cuEventCreate/Destroy` calls.

**2. Fuse along data that is already in registers.** The fusions that worked, by engine:

| Engine | Fusion | Notes |
|---|---|---|
| dsx (step K) | hc_pre + rmsnorm in one kernel (5 blocks) | keeps rmsnorm's summation order, so exact |
| dsx (step K) | RoPE work split across heads | more parallelism for a tiny kernel |
| dsx (step K) | hyper-connection mixes (hc_part + hc_reduce_finish) on a third GPU0 stream beside attention/MoE, joined before the next h write | removes them from the critical path rather than fusing |
| dsx (step K) | router_topk + publish_route (writes picks to mapped memory for CPU/GPU1) in one launch; 384 threads score experts with the same warp selection | see [fused-router-topk-publish](<../moe/fused-router-topk-publish.md>) |
| dsx (C, F2, Y) | combine + deferred injection + 16-byte post copy; shared gate + up + SwiGLU; attention merge + inverse RoPE + fake FP8 | +0.6%, +0.3%, +0.5% |
| Volta | hc post-mix + pre-mix + norm in one launch per token, across the layer boundary when no Engram sits between | `vhc_pp1` / `vhc_pp2` |
| Volta | for <= 8 tokens, the last blocks of the hc dots and of the router finish Sinkhorn and top-k (ticket-style "last block finishes" tails) | |
| Volta | one block builds expert counts, scan, pair lists and buckets; q roped while converting to FP16; the merge undoes the output RoPE; x packs straight from FP32; o_b prep rounds to BF16; o's FP8 rounding left to o_a's prep | same arithmetic, ~13 fewer launches per layer |
| pocket-engine | one kernel per logical step: embed, rmsnorm / add_rmsnorm, silu_mul, a fused GDN decode kernel (conv step + l2norm + gates + recurrence + gated norm), attention prep (q/k norm + RoPE + paged KV write), paged decode attention with the output gate fused, argmax; cuBLAS `gemm_ex` BF16 for projections; raw cudarc driver calls on preallocated buffers | ~2,500 -> ~200 launches per token |
| q4x | `gdn_conv1d_silu_l2norm`; GDN and QSA output norms that emit INT8 activations + per-32 scales in place (Q8_INPLACE); `gemv_bf16_dual_k2048` for in_proj_a + in_proj_b (32x2048 each); `gemv_bf16_aux1_k2048` for the 256-way router logits + 1-row shared_expert_gate (LFUSE) | from Strata |
| Project Maya (external) | wq_a / wkv / compressor wkv / wgate in one launch; 16 wo_a slices in one call; optional single-kernel batching of the few hundred ~2 us int8 quant jobs per token (`MAYA_DS4_Q8_BATCH`) | read, not adopted |

The same Maya study (DeepSeek DS4 engine derived from Strata) also recorded non-fusion features that belong to other
pages: KV stored in DeepSeek's own FP8/FP4 grids (described as lossless, 3.5x smaller); decode attention for <= 7
queries that decodes the selected FP4 rows once into BF16 scratch before a BF16 kernel; tensor-core prompt attention
(`mma.sync m16n8k16` BF16, 16 heads per block, a 520-value stride so `ldmatrix` avoids bank conflicts, query and
probabilities split into BF16 high + low parts); slot save/load to RAM (LRU 4) or disk (~65 MB at 70K tokens, a
12K-token turn in 3.5 s instead of 21 s); and a long-prompt skip for layers 20-39.

**3. Check exactness per fusion.** dsx checked each step at `DSX_ADAPT=0` with equal GPU0 expert counts, because KL
with the adaptive cache on takes discrete values by cache trajectory. Volta reported KL per commit.

**4. Classify what cannot be fused.** The Muse decode_layer lane classified each dependency point by what the
consumer needs: (a) mergeable, (b) a full-row reduction that each consumer CTA could recompute redundantly, (c) a
true all-to-all. Only (a) and (b) are candidates, and the (b) merges all lost (see Results).

## Why it fits the hardware and the model

The payoff scales with the number of small ops per layer and inversely with batch. DeepSeek-V4.1-Flash's
hyper-connections (Sinkhorn-mixed residual streams) and Qwen's Gated DeltaNet layers add many sub-microsecond ops per
layer; at batch 1 on a 3090 or V100 those launch gaps are a measurable share of the token. Inside a CUDA graph each
removed node still saves ~1 us, so graphs and fusion compound rather than substitute.

It stops paying when the neighbor is itself latency-bound and tuned: extra registers, an extra shared-memory pass or
a barrier in a GEMM's critical loop cost on every call. On MI325X, batch-1 decode is pure weight streaming, and
adding an activation or norm to the skinny GEMV slowed it.

## Results

| Project | Hardware, benchmark | Result |
|---|---|---|
| dsx step K | RTX 3090 + i7-12700K CPU experts, DeepSeek-V4.1-Flash, teacher-forced `eval --decode` (1 seq x 1023 steps) | 33.9 -> 35.05 tok/s (+3.4%), exact (adapt-0 KL equal) |
| dsx integrate branch (all kept changes incl. FP8 engram) | same | 33.86 -> 37.03 tok/s (+9.4%); free-running gen 36.7 -> 41.0; GPU0 compute per token 19.49 -> 17.77 ms |
| Volta [revision omitted] | V100, DeepSeek-V4.1-Flash | one session DP 20.9 -> 20.1 ms, HP 18.1 -> 17.2 ms (58 tok/s; 201 with drafts on code); 64 sessions 49.2 -> 47.4 ms (1,349 tok/s); KL 0.127 DP / 0.131 HP |
| pocket-engine rewrite | Qwen3.5-2B, 64 in flight | RTX 5090 282 -> 5,554 tok/s; single stream 96 -> 306 tok/s; H100 7,502 tok/s vs vLLM 0.31.0 5,467 on the same pod (415 vs 346 single stream); 214/217 top-1 vs Transformers (misses were exact BF16 ties) |
| pocket-engine MI325X labs (rejected) | MI325X | SiLU-mul or RMSNorm fused into the skinny GEMV: 5-27% slower; custom MFMA GEMM for 5-64 rows 1.0-2.3 TB/s vs tuned hipBLASLt 2.0-3.3; fused conv on 27B 72.6 / 1,176 vs 74.6 / 1,205 tok/s at 1 / 64 in flight |
| q4x v0.1.0 pass | 2x RTX 3090, Qwen4-35B-A3B | verify 20.8 -> 13.75 ms for the whole pass (fusions not isolated) |
| Muse v57 / v57b / v57c: norm folded into the pooler epilogue | H200, decode_layer | +1.1-1.5 us of epilogue; lost |
| Muse v66: rmsnorm into GEMM1 as a per-stage shared-memory pass with named barrier + `fence.proxy.async` | same | x0.95 |
| Muse v66b: per-fragment norm weight loads in registers | same | x0.75 (an L1 round trip in every MMA step) |
| Muse v68: finalize into the unpooler gemv12 | same, d1 | x0.874 (codegen/register cost on every gemv12 call) |
| Muse v67: keep the kernel, launch it with PDL | same | paid (the only one) |
| Muse persistent toy | same | zero-byte phases ~6 us; grid barrier release 0.8-3.6 us; per-chunk flag waits 134-142 us (worse) |

The Muse audit's ceiling: the reachable dependency points went from 11 to 8, worth ~4 us per layer if the fusions
were free; none were.

Muse serving's prefill list (8x H200 SXM, TP8/EP8 sequence-parallel MoE, 16K chunks, priced from a trace-derived op
model, not built): move the per-row pre-expert RMSNorm before the all-gather and fuse the gather into the expert
kernel (~7 ms per chunk); QK-norm + FP8 convert + KV store in one kernel or the qkv GEMM epilogue (~5 ms);
reduce_partials with residual and norm (~3 ms); post-expert weighted sum in the expert epilogue (3-4 ms, lossless only
with a fixed summation order); post-MoE norm written straight into the all-gather buffer (~1 ms); reduce-scatter
instead of all-reduce for the embedding, with the norm on local rows only (~0.9 ms). Of 112 GB of HBM round trips
per chunk, ~68 GB were locally fusible, about 15 ms one way; total estimate ~20 ms of 502.8 ms (~4%). The largest
HBM-bound excess items were reduce_partials 4.2 ms, the post-expert weighted sum 3.7, the pre-expert RMSNorm 3.7 and
the MoE gather 3.6. The same notes flag the drafter: its context is all-gathered twice where once would do, and its
40960 -> 8192 projection runs on every rank for all rows (0.74 ms) where an 8-way split would take ~0.15 ms.

qfnx's recorded ideas for its K = 5 verify step (unmeasured): one launch that normalizes all verify tokens instead of
per-token split norms (Maya), GDN conv + recurrence + norm in one launch saving 72 launches per step (decodrs),
low-register batch-1 streaming GEMV and single-launch split-K (decodrs), QSA attention prefetch
(`STRATA_ATTN_PF=1`, Dangerous-Strata) and an HC Q8 up-projection with 32 columns per block
(`STRATA_HC_Q8_UP32=1`).

## Tradeoffs and pitfalls

- **Fusing into a latency-bound neighbor can lose** (Muse v57-v68). Price the added work inside the neighbor, not
  just the launch removed; when the edge's cost is the launch gap, PDL on the existing kernel may be the better fix.
- **Exactness is per architecture.** dsx's fused q_b RoPE in the GEMV epilogue was exact on sm_120 but differed by
  1 ulp in ~700 of 4,096 rotated values on sm_86, because FMA contraction of the same expression differs between
  kernels and architectures. Write the form out with intrinsics (`__fmaf_rn`, `__fmul_rn`) and check on the 3090,
  not only the 5090. It stayed off (`DSX_QB_ROPE=1` opt-in).
- **Isolated benches mislead.** An isolated GEMV bench hit the 3090's 250 W limit and overstated `gemv_q8r1`
  (bench -10..-30%, decode +0.4%). Fusing q_a's rmsnorm into its split-K GEMV was exact but slower in the step
  (5.6 -> 9.8 us) and was dropped. Moving a side branch to a parallel stream (dsx Z) gained 0.04 ms, under the
  0.1 ms bar, and stayed off.
- **Diagnose before rewriting.** pocket-engine's first diagnosis, "GPU idle waiting on CPU", was wrong; measuring
  showed the GPU busy running thousands of tiny kernels at ~37% of memory bandwidth.
- **Model-family-specific kernels** (pocket-engine) mean every new architecture needs its own fused kernels.
- **Prefill epilogue fusions** that change summation order (post-expert weighted sum) are lossless only with a fixed
  order.
- On MI325X keep the batch-1 GEMV simple and send 5-256 rows to tuned hipBLASLt ([hipblaslt-tuning-override-table](<../gemm-gemv/hipblaslt-tuning-override-table.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [lingster/decodrs](<https://raw.githubusercontent.com/lingster/decodrs/main/README.md>)
- [Post by @superalesha](<https://x.com/superalesha/status/2128735068805812656>)

## Related techniques

- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)
- [Cluster-split layer-boundary norm with DSMEM reduction](<./cluster-dsmem-boundary-norm.md>)
- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<./deferred-rmsnorm-into-consumer-gemm.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Parallel causal depthwise conv1d + SiLU (+ q/k L2-norm) for GDN](<../linear-attention-ssm/gdn-causal-conv1d-silu-fused.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)
- [Fuse projections that share an input into one launch](<./fused-projections-shared-input.md>)
- [Fused gate + up + SwiGLU (shared expert, MLP and expert GEMM1)](<./fused-gate-up-swiglu.md>)
- [Fused attention prep: Q/K norm + RoPE + FP8 + KV cache write](<./fused-qk-norm-rope-kv-store.md>)
- [Side-stream graph branches for independent decode work](<./side-stream-graph-branches.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<../gemm-gemv/amd-wvsplitk-gemv-decode-lessons.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<../gemm-gemv/hipblaslt-tuning-override-table.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<../methodology/nsys-graph-node-hotspot-ranking.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)
- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)

<!-- END GENERATED REFERENCES -->
