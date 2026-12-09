---
id: kimi-k3-gb300-specialized-decode
name: vLLM Kimi K3 GB300 and sgl-nvidia-mega specialized decode
category: launch-fusion
secondary_categories:
  - moe
  - multi-gpu
  - methodology
summary: "Reference design for batch-1 MoE decode on Blackwell: 23 -> 13 kernels per layer with
  per-batch CuTe DSL kernels, O-proj fused with all-reduce + residual, side-stream next-op L2
  prefetch during communication, last-arriver and per-warp top-k, and DSMEM cluster RMSNorm."
hardware:
  - GB300
  - B300 (SM103)
hardware_features:
  - CuTe DSL
  - NVLink buffers
  - atom.add.acq_rel last-arriver counters
  - ld.volatile polling with %globaltimer deadlines
  - st.async into DSMEM with mbarrier completion
  - thread-block clusters
  - L2 prefetch
model_features:
  - MoE with top-10 routing (sgl-nvidia-mega)
  - shared expert
  - tensor-parallel O-proj all-reduce
models:
  - Kimi K3
  - Qwen3.5 (sgl-nvidia-mega)
bottleneck: latency/launch
related:
  - vllm-dsv4-hopper-specialized-decode
  - cluster-dsmem-boundary-norm
  - l2-prefetch-from-preceding-kernel-or-comm-wait
  - last-arriver-split-merge-ticket
  - warp-top-k-expert-router
  - fused-router-topk-publish
  - flag-in-data-small-allreduce-ll-lamport
  - fused-allreduce-residual-rmsnorm
  - early-expert-weight-tma-before-routing
  - side-stream-graph-branches
  - stop-ptxas-load-reordering
  - async-pdl-race-bug-classes
  - hazy-paged-smem-megakernel
projects:
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: Studied as a reference for the H200 Muse Spark decode layer; Blackwell and multi-GPU, so no
      direct port. The compiler-hoisting hazard was already covered by the Muse brief's
      __ldcg-after-PDL-wait rule
  - project: other:vLLM Kimi K3 specialized decode
    status: default
    date: 2026-10-16
    result: One layer 130 us in 23 kernels -> 69 us in 13 kernels; batch 1 with DSpark 842 tok/s, 1.73x
      stock (GB300)
  - project: other:sgl-project/sgl-nvidia-mega
    status: default
    date: unknown
    result: Chained warp-maxima top-k 13.14 us vs 13.32 us rank-based
lineage:
  origin: vLLM project's Kimi K3 GB300 specialized decode (blog 2026-10-16, written with agents) and
    SGLang/NVIDIA's sgl-nvidia-mega SM103 kernels.
  credit:
    - vLLM project
    - sgl-project (SGLang) / NVIDIA
    - "@Gael_DDOS (pointer to the vLLM post)"
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sgl-nvidia-mega.git
    - https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel
    - https://x.com/Gael_DDOS/status/2116576113535381712
---

## What it does

This is a reference design, not something the project's projects built. vLLM wrote a specialized decode path for Kimi K3 on
GB300 that cut one MoE layer from 130 us in 23 kernels to 69 us in 13 kernels, about 6 us saved per kernel removed
once the accompanying fusions are counted. sgl-nvidia-mega (SGLang/NVIDIA) is a set of SM103 kernels with related
tricks for the routing and norm glue. Neither is a single megakernel: both keep separate kernels and make each
boundary and each small op cheaper. The Muse kernel team read both for mechanisms that port to Hopper.

## How it works

**vLLM Kimi K3 (GB300):**

- **Per-batch-size CuTe DSL kernels.** Small-matrix kernels at batch 1-2, split-K above, rather than one kernel
  for all shapes.
- **O-proj fused with all-reduce and the residual.** The output projection's epilogue writes into the
  communication buffers and the residual add happens in the same kernel. Results are published fence-less into
  NVLink buffers.
- **Side-stream L2 prefetch during communication.** While the all-reduce runs, a kernel on a side stream prefetches
  the next op's weights into L2, so the next GEMM starts at L2 bandwidth.
- **Shared expert on its own stream**, overlapping the routed experts.

**sgl-nvidia-mega (SM103):**

- **Last-arriver top-k.** The router's CTAs each increment an `atom.add.acq_rel` counter when done; the last CTA to
  arrive runs the top-10 selection, so no CTA spins waiting for the others.
- **Lamport mailboxes** for small exchanges: the data word itself carries readiness, with `-0.0` as the empty
  sentinel, `ld.volatile` polling, and a `%globaltimer` deadline so a lost message fails loudly instead of hanging.
- **Per-warp top-k to start the expert ring early.** Each warp computes its own token's top-10 so the expert-weight
  ring can begin loading before CTA-wide routing finishes. Chained warp maxima (repeated warp-max with masking)
  measured 13.14 us against 13.32 us for a rank-based top-k.
- **Separate L2Prefetch kernel** over 16 KiB chunks.
- **Cluster RMSNorm via DSMEM.** A 4-CTA cluster splits the row; CTAs exchange warp partial sums with `st.async` into
  each other's shared memory, completing on an mbarrier, so the norm needs no global round trip.

## Why it fits the hardware and the model

GB300 and B300 have fast NVLink, thread-block clusters with distributed shared memory, and `st.async` with mbarrier
completion, which make cluster-level reductions and fence-less publication into peer buffers cheap. Kimi K3 decode at
batch 1 is MoE with tensor-parallel attention, so the per-layer critical path includes an all-reduce: the only
time to hide weight loading for the next op is during that communication, which is what the side-stream prefetch
does.

For the Muse Spark decode layer on a single H200 the multi-GPU parts do not apply, and Hopper has clusters and DSMEM
but no SM103 features. The routing and norm tricks (last-arriver top-k, per-warp top-k to start weight loads early,
cluster RMSNorm) port directly.

## Results

| source | hardware | measured |
|---|---|---|
| vLLM Kimi K3 | GB300 | layer 130 us / 23 kernels -> 69 us / 13 kernels; batch 1 with DSpark 842 tok/s, 1.73x stock vLLM |
| sgl-nvidia-mega | B300 | chained warp-maxima top-k 13.14 us vs 13.32 us rank-based |

These are the sources' own numbers; the Muse team did not run either.

## Tradeoffs and pitfalls

- **The compiler hoisted activation reads above a synchronization wait.** vLLM's fix was to allow pre-wait loads
  only for static weights, never for activations. This is the same hazard as the Muse brief's rule to switch `x` and
  `topk_ids` reads after a PDL wait from `__ldg` to `__ldcg`, so the Muse kernels already covered it.
- **Some numerical bugs appeared only in full-model evals, never in standalone kernel tests.** The vLLM path was
  written with agents: agents wrote tests and benchmarks, humans reviewed the design and evidence. Gate fused decode
  paths on full-model quality, not only kernel unit tests.
- Fence-less publication into NVLink buffers is only safe when readiness travels in the data itself, as in the
  Lamport mailboxes above; a separate flag written after the data needs a fence. (Our reading; the sources do not
  spell out vLLM's protocol.)
- Blackwell-only and multi-GPU: not a direct port to single-GPU Hopper or to consumer cards.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sgl-project/sgl-nvidia-mega](<https://github.com/sgl-project/sgl-nvidia-mega.git>)
- [Hyper Optimizing Kimi K3 in vLLM: Moving Fast and Responsibly](<https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel>)
- [Post by @Gael_DDOS](<https://x.com/Gael_DDOS/status/2116576113535381712>)

## Related techniques

- [vLLM DeepSeek-V4.1 specialized Hopper decode (PR](<./vllm-dsv4-hopper-specialized-decode.md>)
- [Cluster-split layer-boundary norm with DSMEM reduction](<./cluster-dsmem-boundary-norm.md>)
- [Targeted L2 prefetch issued inside a light kernel or during all-reduce waits](<../low-level-gpu/l2-prefetch-from-preceding-kernel-or-comm-wait.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [Single-warp top-k expert router](<../moe/warp-top-k-expert-router.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<../multi-gpu/flag-in-data-small-allreduce-ll-lamport.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<./fused-allreduce-residual-rmsnorm.md>)
- [Early expert-weight streaming before routing finishes](<../moe/early-expert-weight-tma-before-routing.md>)
- [Side-stream graph branches for independent decode work](<./side-stream-graph-branches.md>)
- [Stopping ptxas from sinking or reordering prefetch loads](<../low-level-gpu/stop-ptxas-load-reordering.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<./hazy-paged-smem-megakernel.md>)

<!-- END GENERATED REFERENCES -->
