---
id: trtllm-decode-schedule
name: "TRT-LLM decode schedule: entry PDL triggers, weight TMA before the wait, and in-kernel L2
  prefetch"
category: launch-fusion
secondary_categories:
  - offload-memory
  - moe
summary: NVIDIA's open TensorRT-LLM PRs for Muse Spark Open schedule the decode chain so each kernel
  triggers its dependents at entry, split-K GEMMs issue weight TMA before griddepcontrol.wait, the
  o_proj L2 prefetch is issued from inside the attention prep kernel instead of a side stream, and
  routing runs in the kernel after the pool GEMM; the sm100 kernels don't port to H200 but the
  schedule does.
hardware:
  - GB300 / Vera Rubin (sm_103, source)
  - H200 (sm_90a, port target)
hardware_features:
  - programmatic dependent launch (griddepcontrol.launch_dependents / griddepcontrol.wait)
  - cp.async.bulk.prefetch.L2
  - TMA
  - CUDA graphs
model_features:
  - sliding-window layers interleaved with full-attention layers
  - pooler GEMM feeding a router
  - MoE with pre-expert RMSNorm + quant
models:
  - Muse Spark challenge model (Muse Spark Open 816B-A42B NVFP4)
bottleneck: latency/launch
related:
  - pdl-trigger-wait-placement
  - pdl-weight-preload-before-wait
  - l2-prefetch-from-preceding-kernel-or-comm-wait
  - l2-weight-prefetch-into-idle-bubbles
  - side-stream-graph-branches
  - trtllm-fused-routing-glue-kernels
  - pdl-edge-selection-co-residency
  - in-gemm-routing-no-prep-kernel
  - vllm-dsv4-hopper-specialized-decode
projects:
  - project: muse-kernel
    status: planned
    date: 2026-10-23
    result: unmeasured on H200; used as the design reference for early triggers and for o_proj prefetch
      placement after our side-stream prefetch kernel lost 2-15%
lineage:
  origin: "NVIDIA TensorRT-LLM PRs #20625 (low-latency optimizations for GB300 and Vera Rubin, base
    feat/musespark-open) and #20844 (base feat/musespark-open-agentx), open, Apache-2.0, by an
    NVIDIA engineer not on the challenge board"
  credit:
    - NVIDIA TensorRT-LLM authors
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20625
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20844
---

## What it does

In a batch-1 decode layer most kernels are short and latency-bound, so the time between kernels and the time spent
waiting for weights matter as much as the kernels themselves. NVIDIA's TensorRT-LLM branch for Muse Spark Open
(GB300 and Vera Rubin) contains a decode schedule that attacks both. Its kernels are written for sm_100/sm_103 (TMEM,
DSMEM cluster reductions) and don't run on H200, but the schedule uses only PTX that exists on sm_90, so the Muse
kernel team took it as a reference for ordering, not as code.

## How it works

Four rules, each with its source location in the PRs as our survey recorded it:

1. **Trigger at entry, wait late** (`triggers_pr20625.py` docstring). The boundary kernel that precedes a GEMM moves
   its `griddepcontrol.launch_dependents` to kernel entry; the norm-gate triggers right after its own wait. The
   split-K GEMM issues its weight TMA before `griddepcontrol.wait` and loads the activation only after the wait,
   because the weights don't depend on the previous kernel. The docstring states the PDL rule that makes this
   matter: "a dependent launches only once every CTA of its predecessor has started", and a prefetch kernel that
   never triggers early blocks the GEMM until it exits.
2. **Prefetch o_proj into L2 from inside the attention prep kernel** (`kernels/batch_dense_gemms/chain.py:17-30`).
   Each prep program, right after its wait, issues one `cp.async.bulk.prefetch.L2` of an equal slice of the o_proj
   weights, so the requests have left the TMA units before the sliding-window FMHA starts. This runs on sliding
   layers only and at most 64 rows. On full-attention layers the FMHA is HBM-bound and the prefetch "only trades
   bandwidth", so it is skipped.
3. **Respect residency** (`kernels/moe_prologue/prologue.py:40-53`). A pool-GEMM CTA needs almost all of an SM's
   shared memory, so behind a router grid that has a CTA on every SM the GEMM cannot become resident until the
   router ends, and its weight stream overlaps nothing. Early triggers only help when the successor fits beside the
   predecessor.
4. **Fold routing into the kernel after the pool GEMM** (`kernels/moe_prologue/prologue.py:1-60`,
   `kernels/pool_into_route/route.py`). Routing, expert placement and the pre-expert RMSNorm + quant read the router
   logits after the wait in the next kernel instead of getting their own launches. Above 8 rows the router is an
   exact BF16x3 split-K kernel (sm100); an sm_90-capable alternative, `_router_tensorcore_kernel` (TF32x3
   `mma.sync`), sits in `modeling_musespark_open.py:648-690` on branch `feat/musespark-open` at `0e868637`.

GEMM dispatch is chosen per call site "in 62-layer chains of cold weights" (`kernels/dense_gemms/dispatcher.py:82-96`):
at 1-2 rows a SIMT direct GEMV wins for every shape (one CTA per 1-4 weight rows, all activation rows in that CTA,
register prefetch); from 3 rows QKV uses split-K 4 and o uses cuBLAS.

## Why it fits the hardware and the model

PDL lets the next kernel's prologue run while the current one finishes, but only if the trigger comes early and the
successor has room to become resident. Putting weight loads before the wait turns each kernel boundary into time
spent streaming weights, which is the step's real floor at batch 1. The o_proj prefetch exploits a property of the
model: sliding-window attention over a short window doesn't saturate HBM, so there is spare bandwidth during the
FMHA, while full-attention layers have none. On H200 the L2 is about 50 MB, smaller than GB300's, which bounds how
much weight a prefetch can park.

## Results

No microsecond numbers are published in either PR, and the Muse team did not port the schedule as a unit, so there is
no H200 measurement of it. What our team had measured before reading it: a side-stream kernel that prefetched the
next weights lost 2-15%, which is the variant `chain.py` warns against (a side-stream join is a full graph
dependency). alygg77's negative results also record that prefetch into L2 from inside sliding attention, and
prefetch of the unpooler during the MoE, did not win (the unpooler lines were evicted); prefetch inside one
persistent kernel that owns the L2 traffic was not measured.

## Tradeoffs and pitfalls

- Check with ncu that sliding attention leaves HBM idle before adding the in-kernel prefetch; on HBM-bound attention
  the prefetch only moves bandwidth around.
- A prefetch kernel that never triggers early blocks its successor until it exits. Any helper kernel in a PDL chain
  needs an entry trigger.
- An early trigger does nothing when the successor's CTAs can't fit beside the predecessor's (pool GEMM behind a
  full-grid router).
- Prefetched lines can be evicted before use if other kernels stream through L2 in between (the unpooler case above).
- The TRT-LLM router shards 32 columns per rank; the Muse judge checked the global top-8, so that part didn't apply.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: low-latency optimizations for GB300 and Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: mid-high-concurrency optimizations for Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20844>)

## Related techniques

- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<./pdl-weight-preload-before-wait.md>)
- [Targeted L2 prefetch issued inside a light kernel or during all-reduce waits](<../low-level-gpu/l2-prefetch-from-preceding-kernel-or-comm-wait.md>)
- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<../low-level-gpu/l2-weight-prefetch-into-idle-bubbles.md>)
- [Side-stream graph branches for independent decode work](<./side-stream-graph-branches.md>)
- [TensorRT-LLM Muse glue kernels: one-kernel routing, 3xTF32 router, fused head norm + gate, norm fused with combine](<./trtllm-fused-routing-glue-kernels.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<./pdl-edge-selection-co-residency.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<../moe/in-gemm-routing-no-prep-kernel.md>)
- [vLLM DeepSeek-V4.1 specialized Hopper decode (PR](<./vllm-dsv4-hopper-specialized-decode.md>)

<!-- END GENERATED REFERENCES -->
