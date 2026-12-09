---
id: expert-tensor-parallelism
name: Expert tensor parallelism instead of expert parallelism
category: multi-gpu
secondary_categories:
  - moe
summary: Shard every routed expert across all GPUs (gate/up split on the intermediate dim, down
  split on K with partial sums, or on output columns with full K after an all-gather) so every GPU
  does the same expert work regardless of routing; it removed the EP skew wait in volta on
  DeepSeek-V4.1, and Muse rejected it because its per-(token, expert) post-norm makes the partial
  reduce 8x larger.
hardware:
  - 8x V100-SXM2-32GB (sm_70) DGX-1 hybrid cube-mesh NVLink2
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch
  - B200 / B300 / GB300 (upstream numbers)
hardware_features:
  - NVLink all-to-all / all-reduce
  - FP32 or BF16 partial-sum transport
model_features:
  - MoE top-6 of 384 (DeepSeek-V4.1) and top-8 of 256 (Muse)
  - shared expert
  - Muse per-(token, expert) post-expert RMSNorm before the weighted combine
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
bottleneck: other
related:
  - moe-expert-split-across-gpus
  - eplb-live-routing-placement-rebalance
  - prefill-helper-experts-p2p
  - head-parallel-attention-mode
  - dp-attention-ep-moe-allgather-alltoall
  - ep-all-to-all-vs-allgather
  - hot-expert-grid-split
  - pad-aware-moe-reduce-under-ep
  - deterministic-fixed-order-reductions
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: "8x V100, 64 sessions: exchange wait ~180 -> ~30 us per layer, 63.9 -> 58.7 ms/step (1,091
      tok/s, 17.0 per session), KL 0.1302; follow-up 3ae7ce5 bounding exchange rows by real token
      counts: one session 23.0 -> 21.2 ms/step, 64 sessions 50.7 -> 48.9 ms"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "8x H200: FP4 expert-TP8 implementation ~122 ms for one layer vs ~2.4 ms/layer for the
      optimized EP trace, killed; K-split down-projection batch 1 142.640 -> 358.832 us, batch 4
      96.832 -> 305.472 us, killed (2026-11-18); full-K-W2 sgl-muse-mega layout planned, estimated
      0.8-1.1 ms per 1-user cycle saved minus 0.3-0.6 ms of extra gathers"
  - project: muse-kernel
    status: rejected
    date: 2026-11-13
    result: "Priced out: post-expert norm makes the cross-rank reduce [tokens x 8, 4096] FP32 instead of
      [tokens, 4096]; at a 16K prefill chunk ~2 ms per layer added against at most 1.25 ms of
      balance gained, so EP = TP stays structural"
lineage:
  origin: "Expert tensor parallelism is the default MoE sharding in vLLM and TensorRT-LLM; the volta
    version was derived independently from nsys traces of EP skew (original to volta per the tested
    revision and DESIGN.md). The full-K-W2 layout that avoids cross-rank partial sums comes from
    Meta's facebookresearch/sgl-muse-mega moe.cuh; SGLang PR #50065 and FlashInfer's
    tp_moe_finalize_rmsnorm are the upstream Muse expert-TP paths."
  credit:
    - project contributors (Volta Main session)
    - Muse serving team
    - Muse Dev D (invariant 20)
    - Meta (facebookresearch/sgl-muse-mega)
    - SGLang contributors
    - FlashInfer contributors
    - vLLM contributors
    - NVIDIA TensorRT-LLM
  confidence: high
  source_urls:
    - https://github.com/facebookresearch/sgl-muse-mega
    - https://github.com/flashinfer-ai/flashinfer/pull/9493
    - https://github.com/sgl-project/sglang/pull/32012
    - https://github.com/sgl-project/sglang/pull/49728
    - https://github.com/sgl-project/sglang/pull/50065
    - https://github.com/sgl-project/sglang/pull/50508
---

## What it does

With expert parallelism (EP), whole experts are placed on GPUs and a token's routed experts run wherever they live.
The router decides how much work each GPU gets per layer, so the GPU that drew the most active experts sets the
pace and the others wait at the exchange. Expert tensor parallelism (expert TP) instead gives every GPU a 1/N slice
of every expert. Each GPU then processes every routed token against its slice, so per-GPU expert work no longer
depends on which experts the router picked.

The cost moves from waiting to communication: each GPU produces a partial result for every routed (token, expert)
pair, and those partials must be combined. Whether that is cheap depends on what the model does between the expert
down-projection and the weighted sum. DeepSeek-V4.1 does nothing there (partials can be summed in any order with the
weighted combine), so volta adopted expert TP. Muse applies an RMSNorm to each (token, expert) output before the
weighted sum, so partials must be reduced per pair before the norm, and the Muse teams rejected it.

## How it works

There are two layouts.

**Layout A: split the intermediate dim, partial down-projection.** For an expert with gate/up `[I, H]` and down
`[H, I]`, GPU g holds gate/up rows `[g*I/N, (g+1)*I/N)` and the matching down columns. Each GPU computes
`down_slice @ act(gate_slice @ x) * up_slice @ x` for its slice, which is a partial sum of the full down output. The
partials are summed across GPUs. In volta (DeepSeek-V4.1, H = 5120, I = 2304, N = 8) each GPU holds gate/up 576 x
5120 and down 5120 x 288 of every routed expert, and the existing all-to-all returns the partials to the token's
home GPU, where they are summed together with the routing weights. The shared expert is split the same way
(`VOLTA_SHARED_TP`) and runs inside the MoE exchange over every exchanged token.

**Layout B: split the intermediate dim, all-gather it, then full-K down-projection split by output columns.** This is
the [facebookresearch/sgl-muse-mega](<https://github.com/facebookresearch/sgl-muse-mega>) design (moe.cuh:17-48), also used by upstream SGLang's
`muse_spark_v12/helion_megakernels/moe_tp4_verify_megakernel.py`. Each rank computes its slice of the intermediate
activation `z`, the ranks all-gather `z`, each rank runs the down projection over the full K for its 1/N of output
columns, and the ranks all-gather those outputs (`zb`). Every rank then holds the full, bitwise identical expert
output and does the post-expert norm, weighting and combine itself, with no cross-rank partial sums. On Blackwell
sgl-muse-mega requantizes `z` to NVFP4; a W4A16 path would gather BF16, about 1 MiB per gather at 16 rows x 8 slots x
4096.

Muse's killed attempt used Layout A with W2 split on K (4096 x 512 per rank), which forced FP32 partials before the
post-norm.

## Why it fits the hardware and the model

Expert TP pays when (1) routing skew across ranks is large relative to the expert time, (2) the partial-sum
transport is cheap, and (3) slicing does not wreck kernel efficiency.

- Volta, 8x V100, DeepSeek-V4.1: whole experts placed 1/8 per GPU left the others waiting ~180 us per layer for the
  busiest one. The partials ride the all-to-all that already existed, the sum happens at the token's home with the
  routing weights, and nothing nonlinear sits in between. The split also helped the kernels: the R = 1 lookup kernels
  dropped from 170 to 64 registers and reached ~680 GB/s against 550 (tests/split_test.cu).
- Muse, 8x H200: invariant 20 in MODEL.md states the structural problem. Each rank holds a partial of every route's
  output, the norm needs the whole vector, so the cross-rank reduce carries `[tokens x 8, 4096]` instead of
  `[tokens, 4096]`: 8 times the bytes, plus FP32 partials to stay lossless under the serving rules. On a 16K prefill
  chunk that adds ~2 ms per layer against at most 1.25 ms of balance gained. Layout B avoids partial sums but adds two
  all-gathers per layer and makes each rank stream narrow 3.4 MiB weight slices.

## Results

| Project | Variant | Conditions | Result |
|---|---|---|---|
| volta | Layout A, VOLTA_EXPERT_TP ([revision omitted]) | 8x V100, 64 sessions | exchange wait ~180 -> ~30 us per layer; 63.9 -> 58.7 ms/step (1,091 tok/s, 17.0 per session); KL 0.1302 |
| volta | exchange rows bounded by real token counts (3ae7ce5, `vsrc_f16`) | one session / 64 sessions | 23.0 -> 21.2 ms/step (47 tok/s; 174 with drafts on code) / 50.7 -> 48.9 ms; KL 0.125 |
| volta | head-parallel shared slice on the 1-token dense kernel `vmoe_b4_n1_r1` (95e1d30, opt-in with --head-parallel) | one session HP | 14.32 -> 13.20 ms (75.8 tok/s; 233 with drafts on code); KL 0.132 HP, 0.128 DP |
| muse-serving | expert TP8, FP4, FP32 partials | 8x H200, one layer | arithmetic matched the grouped backend on 26 of 28 cells; ~122 ms for one layer vs ~2.4 ms/layer for the optimized EP trace: killed |
| muse-serving | K-split of the expert down-projection (2026-11-18) | 8x H200, 20 paired slowest-rank samples | batch 1 142.640 -> 358.832 us (-216.688), batch 4 96.832 -> 305.472 us: killed |
| muse-serving | Layout B (sgl-muse-mega) | estimate | 0.8-1.1 ms per 1-user decode cycle saved (EP imbalance wait measured at 1.3-1.5 ms per cycle) minus 0.3-0.6 ms of extra gathers; planned, not built |

Upstream numbers the Muse research collected (not our hardware):

| Source | Result |
|---|---|
| SGLang PR [#50065](<https://github.com/sgl-project/sglang/pull/50065>) (open; `--ep-size 1` for NVFP4, gate/up sharded on dim 1, down on K, finalize via `flashinfer.comm.tp_moe_finalize_rmsnorm` or an all-reduce of `[T*8, H]` BF16 then the fused post-expert norm; rejects non-SM10x) | B300 TP8 vs EP: +2.8% at 1 user, -0.6% at 8, -12.6% at 32 |
| FlashInfer `tp_moe_finalize_rmsnorm` (small T: expert-owner scatter of BF16 partials summed in FP32 in rank order; from 64/P tokens a token-owner path where rank t%P receives all partials, sums, norms, weights and multicasts; needs H = 4096 top-8 BF16) | B200 TP8 finalize T = 16 14.8 us, T = 256 53.0 us |
| vLLM #64077 (GB300 specialized decode, expert TP at TP8, reshards stock EP weights via NCCL all-to-all and keeps both copies) | 1.53x single-stream for the executor, no isolated ablation |
| TensorRT-LLM blogs | TP4EP2 best for DeepSeek-R1 at batch 1; EP8 142% faster at max throughput; EPLB hottest rank 1.564 -> 0.109 |

The pattern across all of them: expert TP wins only at 1 user or very low concurrency and loses as batch grows,
because skew averages out with more tokens while the partial traffic grows with them.

## Tradeoffs and pitfalls

- Price every op between the expert GEMMs and the combine before proposing a partition change (Muse invariant 20). A
  per-(token, expert) nonlinearity (post-norm) multiplies the reduce by top-k. The early Muse pricing counted eight
  times as many reduction elements, because each routed expert needs its own norm, and expert TP was dropped at that
  review.
- Lossless rules can make it worse: Muse's FP32-partials constraint is stricter than every upstream implementation
  (all send BF16 partials): 2.15 vs 1.07 GB per rank per layer per 16K chunk; another estimate put FP32 transport at
  1.76 GB per rank per layer at 16K prefill and 16x the BF16 EP payload.
- Narrow slices lose GEMM efficiency. FlashInfer [#9493](<https://github.com/flashinfer-ai/flashinfer/pull/9493>) on H100 CUTLASS mixed-input: TP8 slices lose about 2.4x
  (89 vs 213 effective TFLOPS). Marlin requires thread_n >= 64 and thread_k >= 128. In volta the 576-row slices
  made 1-token kernels latency-bound and are not a multiple of 4 row groups, so row groups past N needed guards.
- Every GPU reads 1/8 of every touched expert, so the plan and weight pack are tied to the GPU count.
- Exchange buffers sized for capacity (volta: 512 rows) must be converted, zeroed and processed only up to the real
  token count, or the fixed work dominates at one session (volta 3ae7ce5).
- Layout B's risk is streaming efficiency at 3.4 MiB weight slices.
- The isolated Muse TP8 cells did not price communication or post-expert normalization at all, so the 122 ms
  number is the GEMM side alone.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [facebookresearch/sgl-muse-mega](<https://github.com/facebookresearch/sgl-muse-mega>)
- [perf(moe): optimize SM90 mixed-input CUTLASS MoE backend for TP-dominant workloads](<https://github.com/flashinfer-ai/flashinfer/pull/9493>)
- [Fix FlashInfer fusion for hybrid EP and TP](<https://github.com/sgl-project/sglang/pull/32012>)
- [\[Feat\] eplb: Add ring-buddy expert replication (--ep-dispatch-algorithm ring) for Muse Spark](<https://github.com/sgl-project/sglang/pull/49728>)
- [\[Feat\] muse_spark: Support expert TP (`--ep-size 1`) for NVFP4 checkpoints](<https://github.com/sgl-project/sglang/pull/50065>)
- [\[Perf\] muse-spark: Use global expert density for Marlin tiles](<https://github.com/sgl-project/sglang/pull/50508>)

## Related techniques

- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [EPLB expert placement rebalance from live routing](<../moe/eplb-live-routing-placement-rebalance.md>)
- [Peer-to-peer helper experts for the busiest expert-parallel rank in prefill](<./prefill-helper-experts-p2p.md>)
- [Head-parallel mode: every GPU runs every session with a slice of attention heads](<./head-parallel-attention-mode.md>)
- [Data-parallel attention per GPU with MoE across all GPUs (one all-gather and one all-to-all per layer)](<./dp-attention-ep-moe-allgather-alltoall.md>)
- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<./ep-all-to-all-vs-allgather.md>)
- [Hot-expert grid.z split for skewed prefill](<../moe/hot-expert-grid-split.md>)
- [Pad-aware MoE reduce under expert parallelism](<../moe/pad-aware-moe-reduce-under-ep.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)

<!-- END GENERATED REFERENCES -->
