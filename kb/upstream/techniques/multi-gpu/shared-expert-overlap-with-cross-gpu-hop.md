---
id: shared-expert-overlap-with-cross-gpu-hop
name: Early ROUTE signal to overlap the shared expert with the cross-GPU expert hop
category: multi-gpu
secondary_categories:
  - moe
  - launch-fusion
summary: In a two-GPU expert split, publish the routed-expert inputs and picks to the second GPU
  right after top-k and signal it before computing anything else, then run the shared expert and the
  first GPU's own routed experts while the second GPU's round trip is in flight; on q4x
  (Qwen4-35B-A3B, 2x RTX 3090 without P2P) GPU0's wait for GPU1's partial sums fell to 3.1 us at M=8
  verify.
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via chipset, no P2P/NVLink"
hardware_features:
  - mapped write-combined host memory
  - cuStreamWriteValue32 / cuStreamWaitValue32
  - in-kernel flag store
model_features:
  - shared expert alongside routed experts
  - MoE top-8 of 256
models:
  - Qwen4-35B-A3B
bottleneck: PCIe
related:
  - moe-expert-split-across-gpus
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - fused-router-topk-publish
  - dual-gpu-per-token-bubble-scheduling
  - pipeline-parallel-layer-split
  - write-combined-host-store-coalescing
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: wait_gpu1 = 3.1 us at M=8 verify (profile); GPU1 hop 24.2 us at 4 KB (M=1), 37.5 us at 32 KB
      (M=8)
lineage:
  origin: Original to the project's q4x project (built by the q4x agent swarm's cuda-kernels agent; no
    outside source cited). The general idea of overlapping shared-expert compute with
    expert-parallel communication is common in MoE serving (for example DeepSeek's two-micro-batch
    overlap), but q4x's PCIe flag ordering is its own.
  credit:
    - the project team
    - q4x agent swarm (cuda-kernels agent)
  confidence: high
  source_urls: []
---

## What it does

q4x runs Qwen4-35B-A3B with an asymmetric expert split: GPU0 holds the dense backbone, KV and GDN state, the drafter
and about half of each layer's routed experts; GPU1 holds the other half. Every MoE layer GPU0 must send the token
activations and expert picks to GPU1, wait while GPU1 computes its share, and add GPU1's partial sums back. GPU1 is
behind a PCIe 3.0 x4 chipset link with no P2P, so one round trip costs 24-38 us.

If GPU0 did its own work first and only then signalled GPU1, it would sit idle for the whole round trip. The fix is
ordering: signal GPU1 the moment the routing is known, and give GPU0 the work that does not depend on GPU1 (the
shared expert and its own routed experts) to do in the meantime.

## How it works

Per MoE layer, on GPU0's stream:

1. Router GEMM and softmax top-8.
2. Write the routed-expert input `x` ([M, 2048] BF16 for decode, Q8_0 for prefill) and the picks ([M, 8] ids and
   weights) into mapped write-combined host memory, then bump the monotonic `ROUTE` flag. For decode (`sub <= 8`) a
   one-CTA kernel `router_topk8_publish_t8_inline` does the top-8, the publish and the flag store in one launch (one
   warp per token), which removed a separate `cuStreamWriteValue32` per layer (4.1 us x 40 layers = 149 us per step of
   CUDA graph bubbles). For larger batches a stream `write_value` follows the publish kernel.
3. GPU0 computes the shared expert, then its own resident routed experts.
4. GPU0 waits on GPU1's flag and adds GPU1's partial sums, then combines.

On GPU1's stream, in parallel: `wait_value(ROUTE >= seq)`, copy `x`, picks and weights into local VRAM once, run its
resident unique experts at full HBM bandwidth, write [M, 2048] partial sums into the mapped buffer, and bump its own
flag.

```
GPU0: router+top8 -> publish x,picks; ROUTE=seq -> shared expert -> own experts -> wait GPU1>=seq -> combine
GPU1:                       wait ROUTE>=seq -> copy in -> experts -> write partials; GPU1=seq
```

Flags carry a monotonically increasing sequence number and waiters use "greater or equal", so nothing needs resetting
between layers or graph replays.

## Why it fits the hardware and the model

The trick needs independent work on GPU0 that is about as long as the hop. Qwen4's shared expert plus GPU0's half of
the routed experts fills it at verify widths: at M=8 the measured residual wait was 3.1 us against a 37.5 us hop. At
M=1 GPU0's work is smaller and more of the hop shows, which is one reason a two-stage layer pipeline (`pp2`) is
slightly faster for raw M=1 decode on this box. A model without a shared expert, or a box with fast P2P, would get
less from it.

## Results

| Measurement | Value |
|---|---|
| Handoff hop, mapped WC memory + stream memory ops | 24.2 us at 4 KB (M=1), 37.5 us at 32 KB (M=8) |
| GPU0 wait for GPU1 after reordering (`wait_gpu1`) | 3.1 us at M=8 verify |
| Separate flag write per layer removed by the inline publish | ~4.1 us x 40 layers = ~149 us per step of graph bubbles |

The ROUTE-first ordering is part of q4x's default expert-split path; no before/after decode number for the reordering
alone was recorded.

## Tradeoffs and pitfalls

- **The flag must follow the data.** With write-combined memory, the activation stores must be visible before GPU1
  sees the flag; q4x relies on the stream ordering of the publish kernel and the flag write, or on the in-kernel store
  order in the fused publish kernel (see [lock-free-cross-gpu-handoff-mapped-host-wait-value](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>) and
  [write-combined-host-store-coalescing](<../low-level-gpu/write-combined-host-store-coalescing.md>)).
- **Use monotonic sequence numbers.** Zeroing flags between layers adds writes and race windows; `>=` waits on a
  counter avoid both.
- **GPU1 can park early.** In the speculative loop GPU1's verify CUDA graph is launched while GPU0 is still running the
  DFlash2 drafter (~865 us), so it parks at `route_flag >= 1`; the code comment credits this with taking ~245 us of
  CPU/PCIe graph launch latency off the critical path.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Shrinking dual-GPU per-token wait bubbles: late aux enqueue, in-kernel fenced flag store, GPU1 graph pre-launch](<./dual-gpu-per-token-bubble-scheduling.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<./pipeline-parallel-layer-split.md>)
- [Coalesced full-burst stores into write-combined host memory](<../low-level-gpu/write-combined-host-store-coalescing.md>)

<!-- END GENERATED REFERENCES -->
