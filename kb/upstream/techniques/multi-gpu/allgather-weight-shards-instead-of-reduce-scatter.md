---
id: allgather-weight-shards-instead-of-reduce-scatter
name: All-gather the projection weight shards instead of reduce-scattering activations in long prefill
category: multi-gpu
secondary_categories:
  - prefill-batching
  - gemm-gemv
summary: In long sequence-parallel prefill passes, gather the row-parallel output projection's full
  weight during the previous layer's expert kernel and run one full-K GEMM per rank whose output is
  already that rank's row shard, because the activation reduce-scatter moves more bytes than the
  weight does.
hardware:
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch node
hardware_features:
  - NVLink all-gather on a side stream with its own NCCL communicator
  - FP32-accumulate cuBLAS GEMM
  - breakable prefill CUDA graphs
model_features:
  - TP8 row-parallel o_proj (1024 -> 8192 per rank)
  - sequence-parallel prefill rows
  - long MoE expert kernel per layer to hide the gather behind
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - fused-matmul-reduce-scatter
  - sequence-parallel-layernorm-rs-ag
  - copy-engine-allgather-overlapped-with-shard-gemm
  - early-allgather-on-comm-stream
  - prefill-helper-experts-p2p
  - ep-all-to-all-vs-allgather
  - comm-compute-overlap-prior-art
  - side-stream-graph-branches
projects:
  - project: muse-serving
    status: default
    date: 2026-11-17
    result: Saved 24.45 ms per 16K-token prefill chunk (direct test, 8x H200); official judge run
      2.7972x stock, +2.12% over Form A (2.7390x); wall -2.70% / -2.19% at 16 / 32 users, +0.38% at
      4 users; 70-conversation agreement 0.96733 vs Form A 0.96589
lineage:
  origin: "The weight-gather-instead-of-activation-exchange idea is published: MoE-Prefill (arXiv
    2605.02960) swaps per-layer activation all-to-all for an async weight all-gather in long
    prefill, and Zyphra's TSP (arXiv 2604.26294) finds the weight path wins once B*S exceeds about
    8h. The Muse serving Research agent applied it to the o_proj reduce-scatter as hypothesis AF in
    the Nov 14 deep pass; Dev D and Dev B built it and codex-a qualified it."
  credit:
    - MoE-Prefill authors (arXiv 2605.02960)
    - Zyphra (TSP, arXiv 2604.26294)
    - Snowflake Arctic Shift Parallelism (arXiv 2507.11830, Ulysses-style SP in serving)
    - Muse Research agent
    - Dev D
    - Dev B
    - codex-a
  confidence: high
  source_urls:
    - https://arxiv.org/html/2507.11830v1
    - https://arxiv.org/html/2604.26294v1
    - https://arxiv.org/html/2605.02960v2
---

## What it does

In tensor-parallel attention the output projection o_proj is row-parallel: each of the 8 ranks holds a K-slice of
W_o, computes a partial [T, 8192] output, and the partials are reduce-scattered so each rank ends with its T/8 rows of
the summed result. Under sequence-parallel prefill on the Muse Spark serving stack (8x H200, SGLang fork), that
reduce-scatter moved about 235-268 MB per rank per layer for a 16K-token chunk and was exposed for 17-20 ms per
chunk. It already ran at the NVLink floor, so it could not be made faster, only replaced with fewer bytes.

The full W_o is [8192, 8192] BF16, about 117-134 MB. For long chunks that is less than the activation bytes. AF
("all-gather the weights") gathers the weight shards for layer L+1 while layer L's expert kernel runs, then each rank
computes its own output rows with a single full-K GEMM. The result is already the rank's row shard, so there is
nothing to reduce. The 8 partial GEMMs and the 65 us `reduce_partials` step also disappear.

## How it works

`OProjGatherSchedule` (in `layers/muse_spark/muse_spark_o_proj_gather.py`) owns one full-W_o BF16 buffer
[8192, 8192] plus one NCCL staging buffer, 268 MB together per rank. They are allocated in `post_load_weights`, so
before KV-cache sizing, which keeps the memory accounting honest.

1. `begin_pass` turns AF on for SP passes with at least `MIN_ROWS` tokens. The placeholder was 16,384 until the
   crossover bench ran; production uses 4,096.
2. `start_next(L)` runs just before layer L's expert kernel (after the side-stream exit gathers join, or before a
   dense layer's MLP) and starts gathering layer L+1's shards on its own pynccl communicator and side stream.
3. Layer L+1 waits for the gather and calls `af_o_proj(x_padded, w_full)`: one FP32-accumulated GEMM over full K, with
   x padded to a multiple of tp. An all-to-all after attention moves about 29 MB so each rank holds the attention
   output for its rows across all heads.
4. Layer 0 keeps the point-to-point reduce-scatter, because its gather would have nothing to hide behind. A layer
   whose gather was not started falls back to the reduce-scatter.

The first design used two ping-pong W_o buffers. Dev B's version uses one w_full plus staging, since layer L+1's
gather is ordered after layer L's `af_o_proj` on the main stream; only one gather is in flight at a time.

The wait moved from the o_proj call to just before layer L's attention. Breakable prefill graphs run attention
eagerly (`radix_attention`'s `use_eager_attention`), so each attention ends a captured segment, and a side stream
forked across that boundary fails capture. Starting the gather before layer L-1's experts and waiting before layer
L's attention keeps fork and join inside one captured segment. The gather still overlaps layer L-1's experts, the
MoE reduce-scatter and layer L's qkv.

AF is built only when every o_proj's SP matmul is the bias-free `p2p_rs` path (Hopper SP). There is no flag or env
var.

## Why it fits the hardware and the model

The trade is bytes: for a 16K chunk the weight (117 MB) is half the activation reduce-scatter (235 MB), and the
gather can hide behind the previous layer's 2.3 ms expert GEMM loop, while the reduce-scatter sat on the critical
path. The crossover depends on rows per pass. Zyphra's TSP puts it at about B*S > 8h. On Muse, the crossover bench
showed net savings of 25.7 us at 2,048 rows and 49.0 us at 2,816 rows (after counting the expert-kernel slowdown
from the concurrent gather), but the production cutoff stayed at 4,096 rows. Short passes and decode never use it:
the weight bytes would dwarf the activations.

It needs a long kernel to hide behind. On a dense model without a 2 ms expert phase, the gather would be exposed.

## Results

All numbers are on 8x H200 SXM, Muse Spark Open 816B-A42B NVFP4 with a DFlash2 drafter, judged against stock SGLang.

| Measurement | Result |
|---|---|
| Research estimate (Nov 14) | -12 to -18 ms per 16K chunk, +1.3% to +1.9% score |
| Isolated FP32 test | 16.75 ms saved per 16K chunk |
| Direct 16K-chunk test (codex-a, Nov 17) | 24.45 ms saved per chunk |
| Full comparison vs Form A | wall +0.38% at 4 users, -2.70% at 16, -2.19% at 32; the 1-user arm hit a slow state (76.59 vs 73.43 s) and was ruled ineligible |
| Official judge run 72c9f502ee344db5 (Nov 17) | 2.7972x stock (2.8248 / 2.7561 / 2.8458 / 2.7633 at 1 / 4 / 16 / 32 users), +2.12% over Form A's 2.7390x |
| Quality | first/later-turn agreement 0.95 / 0.97, prefill/decode KL 0.051 / 0.013, no short answers |
| 70-conversation stock comparison | 910 requests, 200,200 positions: agreement 0.96733 (AF) vs 0.96589 (Form A), NLL 0.19326 vs 0.19923 |
| Memory | peak 1.6 GB below stock despite +268 MB per rank |
| Crossover diagnostics | 2,048 rows: 25.7 us net saving; 2,816 rows: 49.0 us; cutoff kept at 4,096 |

Rejected or held variants: the native two-bucket AF variant passed technical gates but its activation could not be
proven and wall rose 1.26% / 0.26% at 16 / 32 users (held). A copy-engine transport for the gather lost 2.4 ms per
chunk (killed). An earlier AF build saved 16.75 ms per chunk in the isolated test but was held at the time on TP4
quality failures, before the corrected FP32 version qualified. AF on the earlier next5f base improved full wall 10.16% / 0.32% / 3.75% / 2.97% but was held for an
unrelated MoE source review; AF combined with coarse MoE (next5i) had its 1-user timing invalidated by the slow-state
screen.

## Tradeoffs and pitfalls

- Memory: +268 MB per rank, inside the challenge's +2 GB cap. Allocate before KV sizing.
- Not bit-identical to the reduce-scatter path: the full-K GEMM sums K in one FP32 accumulator where the RS path sums
  BF16 partials. It was qualified by teacher-forced agreement and the 70-conversation stock comparison, not equality.
- Graph capture: the side-stream gather must start and wait inside one captured graph segment. Forking a side stream
  across an eager attention boundary fails capture.
- The gather runs beside the expert helpers' P2P pulls inside the expert kernel's launch. The first kill bench
  measured it beside the grouped GEMM only, so the real contention had to be checked in serving.
- The kill rule set up front: kill if under 150 us per layer saved, or if the weight gather slowed the 2.3 ms GEMM
  loop by more than 5%.
- A 1-user arm entering a slow state can invalidate a whole comparison; screen for it before reading wall times.
- Two follow-ups on AF were priced on Nov 18 and held at zero credit. A fixed cache of sixteen full 128 MiB BF16 O
  banks per GPU (primed once after load, marked ready before attention) would remove 112 remote calls per rank and
  15,032,385,536 logical bytes across TP8 per eligible chunk, but costs 2 GiB per rank against about 1.6 GB of scored
  headroom and needed at least 8 ms off a 16K chunk's last-finishing rank (worth about +0.96-1.04%) with no
  dependency data to show it. Splitting the projection over four rank pairs (each pair owns a token group, each rank
  half the output features, one full-K GEMM, then a partner exchange) cuts the remote receive payload at 4,096 rows
  from 119 to 74 MiB per rank per layer but only from 140 to 128 MiB at 16K, and the published AF summaries did not
  connect transfer completion to the next FFN's start, so it stayed a research brief. A silent fallback is the risk in
  the cache design: losing the ready flag selects the partial-reduction path without an error.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Arctic Inference with Shift Parallelism: Fast and Efficient Open Source Inference System for Enterprise AI](<https://arxiv.org/html/2507.11830v1>)
- [Folding Tensor and Sequence Parallelism for Memory-Efficient Transformer Training & Inference](<https://arxiv.org/html/2604.26294v1>)
- [ZeRO-Prefill: Zero Redundancy Overheads in MoE Prefill Serving](<https://arxiv.org/html/2605.02960v2>)

## Related techniques

- [Fused matmul + reduce-scatter for the output projection (torch symm_mem)](<./fused-matmul-reduce-scatter.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<./copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Early expert-input all-gather on a side communication stream](<./early-allgather-on-comm-stream.md>)
- [Peer-to-peer helper experts for the busiest expert-parallel rank in prefill](<./prefill-helper-experts-p2p.md>)
- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<./ep-all-to-all-vs-allgather.md>)
- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<./comm-compute-overlap-prior-art.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)

<!-- END GENERATED REFERENCES -->
