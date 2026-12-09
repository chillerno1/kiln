---
id: fused-router-latent-projection-gemm
name: Router logits and latent/pooler projection in one GEMM launch
category: gemm-gemv
secondary_categories:
  - moe
  - launch-fusion
  - prefill-batching
summary: The MoE router and the latent (pooler) projection read the same input, so their weight rows
  can be concatenated and computed by one GEMM, with the router columns kept in FP32 and the
  projection columns in BF16; this removes a launch and an activation read and, more importantly,
  takes the router chain off a starved side stream.
hardware:
  - H200 (sm_90a)
  - B200 (sm_100a, published TRT-LLM numbers)
hardware_features:
  - mma.sync m16n8k16 BF16 with FP32 accumulation
  - cuBLASLt FP32-output GEMM
  - cp.async
  - mbarrier
  - PDL
model_features:
  - FP32 router 256 x 8192 computed as BF16 hi + lo GEMMs
  - latent pooler projection 8192 -> 4096 on the same input
  - MoE routing on the critical path
models:
  - Muse Spark challenge model (prefill_layer)
  - DeepSeek-V3/R1 (TRT-LLM original)
bottleneck: latency/launch
related:
  - exact-fp32-router-bf16-hi-lo-split
  - exact-fp32-router-ffma-tiny-m
  - trtllm-fused-routing-glue-kernels
  - early-pre-expert-norm
  - fused-router-topk-publish
  - pdl-weight-preload-before-wait
  - interleaved-paired-ab-order-swap
  - in-gemm-last-cta-split-k-reduce
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "Router concat (one N512 GEMM): official score 1.4255 -> 1.4439. Joint pooler + router at
      turn 1 only: turn-1 sliding x1.0117-1.0153, ~+0.4% board on H200. Codex's all-shape version
      rejected: T753 -0.57% time, T16384 +0.81%"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: Killed when done through cuBLAS; a dedicated GEMV-class kernel was never tried
  - project: muse-kernel
    status: planned
    date: unknown
    result: Not built; predicted to remove the side-stream router and its graph join, which blocks PDL
      into the MoE (confidence medium)
  - project: other:tensorrt-llm (studied by muse-kernel)
    status: default
    date: unknown
    result: "Published B200 L2-warm router GEMM vs cuBLAS: M=1 2.79 vs 7.36 us, M=8 3.77 vs 7.62, M=16
      4.70 vs 6.64; TRT-LLM blog: Fuse_A GEMM +6%, Fuse_A + router +14%"
lineage:
  origin: NVIDIA TensorRT-LLM's DeepSeek-V3 min-latency kernels compute router columns (FP32 out) and
    latent-projection columns (BF16 out) in one mma.sync launch; TRT-LLM's Muse Spark Open PRs port
    the idea. The library-GEMM versions (router hi/lo concat, joint pooler + router producer) were
    built by the project's Muse Codex team and Dev D.
  credit:
    - NVIDIA TensorRT-LLM
    - the project's Muse Codex team
    - Muse Dev D session
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20625
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20844
    - https://nvidia.github.io/TensorRT-LLM/blogs
---

## What it does

In the Muse Spark layer (and in DeepSeek-V3), two products read the same normalized hidden state: the MoE router
(256 x 8192, required to be FP32 in Muse) and a latent projection (the "pooler", 8192 -> 4096, BF16). Run separately
they pay two launches and two reads of the activation. In Muse prefill the bigger cost was scheduling: the router
GEMM ran on a side stream next to the much larger pooler GEMM, got starved, and its chain (router -> routing ->
expert sort -> gather) finished about 26 us after the pooler, delaying the MoE.

Concatenating the router rows and the projection rows into one weight matrix lets one GEMM produce both outputs.
The router columns must keep FP32 accuracy and the projection columns must match a BF16 GEMM, so the fused kernel
either writes two output dtypes (TRT-LLM's dedicated kernel) or writes FP32 for everything and rounds the projection
columns back to BF16 where they are consumed (Muse's library-GEMM version).

## How it works

**Exact FP32 router as BF16 hi + lo.** Muse computes the FP32 router with BF16 tensor cores by splitting each FP32
weight into a BF16 high part and a BF16 low residual and summing both products in FP32 (see
[exact-fp32-router-bf16-hi-lo-split](<./exact-fp32-router-bf16-hi-lo-split.md>)). That gives two 256-row GEMMs per router.

**Step 1, router concat (Codex v17).** One N512 library GEMM over the stacked hi and lo rows, with the FP32 term
addition fused into the routing kernel (`_routing_concat_kernel`), replaced two N256 GEMMs and a materialized add.
Both full-K products remain; the gain is one fewer GEMM and one fewer intermediate.

**Step 2, joint pooler + router producer (Codex prefill-pool-router-joint-v1, Dev D v28c).** The pooler rows and
the router hi + lo rows are concatenated and computed by one FP32-output library GEMM. Consumers read the joint
output in place with strided column access: a new RMS helper (31 registers, no spills) reads the pooler columns and
rounds them to BF16 before the RMS reciprocal square root, so the pooler values are bit-identical to the separate
BF16 GEMM's (all 37,748,736 prepared BF16 values matched by raw bits in the Codex check). The routing helpers read
the router columns directly. Router FP32 values differed from the separate path by about 5.68e-6 relative L2,
from summation order.

**TRT-LLM's dedicated kernel.** `routerGemmMma` (dsv3RouterGemm.cu:217-405) uses `mma.sync m16n8k16` BF16 with FP32
accumulation. One warp owns a 16-token x 8-expert tile over a K slice, 14 warps split K, and partial sums are
reduced in shared memory in warp order (deterministic). CTAs whose column index is past `kNumExperts` switch the
weight pointer and the output dtype, so the same launch writes FP32 router logits and BF16 latent columns. The
companion `fused_a_gemm_kernel` swaps A and B (7168 -> 2112), uses tile_m = 16 rows per CTA (132 CTAs, one wave),
2 warps loading A, 2 loading B and 4 doing MMA with a 4-way in-CTA split-K, and a `cp.async` + mbarrier ring of up
to 16 stages x 256 K. TRT-LLM's blog says it prefetches most weights into shared memory under PDL, overlapped with
the one-shot AllReduce.

## Why it fits the hardware and the model

At decode (M = 1-16) the router and projection GEMMs are tiny and launch- and latency-bound, so one dedicated
kernel beats two cuBLAS calls by a wide margin (2.79 vs 7.36 us at M = 1 on B200). At prefill (M = 753 to 16,384)
the products are large and library GEMMs are near peak, so the win comes only from scheduling: the joint GEMM can
no longer be starved by the pooler because it is the pooler. That also explains the shape dependence: at T = 753
the router chain was on the critical path and the joint producer helped; at T = 16,384 the larger joint problem,
extra FP32 output traffic and later router publication cost more than they saved.

The trick needs the two products to share an input and to be needed at about the same time. It fails when one
output must be published much earlier than the other (the joint output becomes available only when the whole GEMM
finishes) or when the extra output precision (FP32 for the projection columns) costs significant traffic.

## Results

| Version | Hardware | Condition | Result |
|---|---|---|---|
| Router concat (Codex v17, one N512 GEMM) | H200 | official prefill_layer score | 1.4255 -> 1.4439 |
| Joint producer, all shapes (Codex 9bd676f4) | H200 | T = 753 / T = 16,384, 24 balanced pairs | 765.872 -> 761.494 us (-0.57%) / 9059.488 -> 9132.844 us (+0.81%): rejected |
| Joint producer, turn 1 only (Dev D v28b, with v28a tail tiles) | H200 | vs v26, all 8 cases | turn-1 sliding x1.0105 [1.0071, 1.0133], full x1.0041; ~+0.3% board |
| Joint producer only (Dev D v28c) | H200 | vs v26 | turn-1 sliding x1.0153 [1.0133, 1.0199], full x1.0056; board x1.0044 |
| v28c, order-swapped repeat | H200 | v26 as source vs v28c | x1.0117 [1.009, 1.0148] sliding, x1.0045 full; promoted, ~+0.4% board |
| TRT-LLM routerGemmMma (published) | B200, L2-warm | M = 1 / 8 / 16 vs cuBLAS | 2.79 vs 7.36 / 3.77 vs 7.62 / 4.70 vs 6.64 us |

Codex's rule required a gain at both T = 753 and T = 16,384, and the 16K loss (0.80%) exceeded the measured control
deviation (0.26%), so the fixed implementation was rejected with zero board gain booked. Dev D first skipped the
port (estimated +0.2% at best, and a simple port with an 18 MB BF16 conversion copy would add 5-7 us), then built it
restricted to turn 1, where the router chain was the critical path, measured it three times in both orders, and
promoted it.

## Tradeoffs and pitfalls

- The gain is shape-specific. Restrict the fused producer to the shapes where the router chain is on the critical
  path, and verify with paired A/B in both orders (see [interleaved-paired-ab-order-swap](<../methodology/interleaved-paired-ab-order-swap.md>)).
- A naive port that copies the pooler columns to a contiguous BF16 buffer and the router columns to a contiguous
  FP32 buffer costs about 5-7 us and cancels the gain. Consumers have to read the joint output strided, in place.
- Bit-exactness of the projection needs the BF16 roundback before the RMS math. The Codex PTX check confirmed the
  roundback happens before `rsqrt`; static BF16 narrowing sites rose from 8 to 24 in the new helper.
- The Codex result could not attribute the 16K loss to one cause: the larger library problem, expanded FP32 output
  traffic, later router publication and changed allocation lifetimes all moved together.
- A 31 vs 32 register count gives no occupancy claim by itself.
- For decode, the Muse research notes propose folding the router hi + lo rows into the coded pooler GEMM with top-8
  in its epilogue, to remove the side-stream contention that cost +5.8 us per layer in an earlier decode attempt
  even though qkv + pooler got 3.6 us faster. That is planned, not built.
- In decode, Muse v10 tried the router-into-pooler fold through cuBLAS and dropped it. The research pass
  (`research/decode-layer-fusion.md`, finding 4) noted that only a dedicated kernel with a per-CTA weight pointer and
  output dtype had not been tried, and that the side-stream router's join is a full CUDA-graph dependency that also
  blocks PDL into the MoE.
- TRT-LLM's tile_m = 16 choice gives 132 CTAs for its shape; Muse's QKV at tile_m = 16 would be 144 CTAs (a second
  wave), and a GLM comment in TRT-LLM shows the tile_m = 32 fix.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: low-latency optimizations for GB300 and Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: mid-high-concurrency optimizations for Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20844>)
- [nvidia.github.io/TensorRT-LLM/blogs](<https://nvidia.github.io/TensorRT-LLM/blogs>)

## Related techniques

- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<./exact-fp32-router-bf16-hi-lo-split.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<./exact-fp32-router-ffma-tiny-m.md>)
- [TensorRT-LLM Muse glue kernels: one-kernel routing, 3xTF32 router, fused head norm + gate, norm fused with combine](<../launch-fusion/trtllm-fused-routing-glue-kernels.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<../launch-fusion/early-pre-expert-norm.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)

<!-- END GENERATED REFERENCES -->
