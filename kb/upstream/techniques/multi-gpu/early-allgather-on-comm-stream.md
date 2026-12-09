---
id: early-allgather-on-comm-stream
name: Early expert-input all-gather on a side communication stream
category: multi-gpu
secondary_categories:
  - launch-fusion
  - prefill-batching
summary: In sequence-parallel prefill, start the all-gather of the pooled expert input on a side
  stream right after the pooler GEMM produces it, so it overlaps the router and post-routing kernels
  on the main stream, and join before the expert kernel.
hardware:
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch node
  - H200:4 test rig
hardware_features:
  - CUDA streams and events
  - NCCL all-gather
  - CUDA graph capture of multi-stream work
model_features:
  - MoE with a pooler GEMM before routing
  - sequence-parallel MoE layers
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model) + DFlash2 drafter
bottleneck: latency/launch
related:
  - comm-compute-overlap-prior-art
  - sequence-parallel-layernorm-rs-ag
  - copy-engine-allgather-overlapped-with-shard-gemm
  - side-stream-graph-branches
  - cuda-graph-lifetime-safety-rules
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "Kill test TP4, 4,096 rows per rank (100.7 MB gathered per rank): 915.7 -> 820.6 us per
      layer tail, bit-equal; shipped inside speed3 (official 2.569x, about +1.7% over next2 with
      other items, not isolated)"
lineage:
  origin: Original to the Muse serving team (Dev B, item 3 of the SP prefill list); comm/compute
    overlap on a side stream is a standard pattern, but no outside source is cited for this change.
  credit:
    - Muse serving Dev B
  confidence: medium
  source_urls: []
---

## What it does

In the Muse serving stack's sequence-parallel (SP) prefill, each rank holds a slice of the prompt rows. Before the
experts run, the expert input (the output of the pooler GEMM), the top-k scores and the top-k ids are all-gathered so
every rank sees every row routed to its rank-local experts. In the stock code that gather was issued only after the
router, the routing kernel and about a dozen small post-routing kernels had run, so it sat fully exposed between them
and the pre-expert RMSNorm. The change starts the expert-input gather on a side stream as soon as the pooler GEMM has
written its output, lets routing run on the main stream at the same time, and joins the streams just before the
expert kernel.

## How it works

Dev B's profile of real prefill (620 big gathers: 62 SP MoE layers x 10 chunks) showed one layer's timeline: the
pooler ends at about -78 us relative to the gather, the router GEMM runs on another stream, then the routing kernel,
then about 12 small post-routing kernels, then three gathers back to back. The big gather took a median of 373.7 to
376.8 us and nothing ran on any other stream during it. The gap from pooler end to gather start was 78.3 / 81.2 /
83.5 us at p10 / p50 / p90. The expert input itself does not depend on routing, so it can leave as soon as it exists.

The implementation is a small helper, `layernorm_sp.SideStreamExitGathers`:

- `start` issues `sp_exit_gather` on a side stream ordered after the current stream (an event recorded on the main
  stream, waited on by the side stream). The expert-input gather starts right after the pooler GEMM. The
  `topk_scores` and `topk_ids` gathers follow on the same side stream after routing has produced them.
- `join` makes the current stream wait on the side stream before the experts read the gathered buffers.
- The bytes and the NCCL call sequence are unchanged, and all three gathers stay on one stream, so the NCCL ordering
  every rank sees is the same as before.
- The old path is kept when the experts capturer is on (it issues its own gather in between) and at TP1.

Before shipping, Dev B checked that no other NCCL call happens between the pooler and the join: the EPLB recorder
collects only at dump time or step end, the router and routing are rank-local, and pynccl issues on the current
stream. A second NCCL call on the main stream inside that window would interleave with the side-stream gather and
could deadlock ranks that see the two calls in different orders.

## Why it fits the hardware and the model

On an 8x H200 NVLink node the all-gather of a 16K-row chunk is hundreds of microseconds of NVLink time, while the
router and routing kernels between pooler and experts are small and latency-bound. Running them under the gather
hides their ~80 to 90 us. The win depends on the model computing the expert input before routing (Muse's pooler
output feeds both the router and the experts); if the expert input were the router's output, there would be nothing
to overlap.

## Results

| Test | Conditions | Before | After |
|---|---|---|---|
| Kill test | TP4, 4,096 rows per rank, 100.7 MB gathered per rank | 915.7 us per layer tail | 820.6 us, bit-equal |
| TP4 in-domain A/B vs stack-speed1 | final_smoke.py, 24/24 prompts compared, branch counters confirm every SP MoE exit gather went through the new path | | logprob differences within the base's own pass-to-pass noise at concurrency 4, one cell over at concurrency 1, 0.01 over at 8; read as rig noise and rerun with 3 passes per arm |
| End to end | shipped inside the speed3 stack on Nov 14 | next2 2.527x | speed3 2.569x official (about +1.7%, together with several other items) |

The end-to-end gain was never isolated from the other speed3 items (prefill expert helpers, lazy chat decode, coarser
barriers, batched HiCache write-back and others).

## Tradeoffs and pitfalls

- Do not use `record_stream` on buffers used across the side stream during CUDA graph capture. It defers the frees
  to the end of capture, which would keep about 16 MB x 62 layers alive per captured size. Dev B allocates the gather
  buffers on the main stream and holds a reference until the join instead.
- The gather must be the only collective in flight on the communicator between start and join; audit every code path
  (recorders, capturers, other parallel groups) that might issue one.
- GPU memory rose by about 2 MiB on two ranks; nothing else measurable.
- The tests cover eager and graph replay, main-stream GEMMs and fresh allocations between start and join, and bit
  equality against the old `sp_exit_gather` at 4,096 and 517 rows per rank.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<./comm-compute-overlap-prior-art.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<./copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)

<!-- END GENERATED REFERENCES -->
