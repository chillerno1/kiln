---
id: pcie-streaming-of-missed-experts-to-gpu
name: Streaming CPU-picked experts to the GPU over idle PCIe time
category: offload-memory
secondary_categories:
  - moe
  - methodology
summary: Copy experts the CPU would otherwise compute to the GPU over idle link time during decode,
  ideally gated by timing 8-token stretches with and without streaming; on dsx's RAM-bound CPU path
  the copies added DRAM traffic and GPU0 SM work, and decode fell at every copy count.
hardware:
  - 2x RTX 3090 (sm_86) + i7-12700K + 128 GB DDR4
hardware_features:
  - PCIe 4.0 x16 host link
  - mapped pinned host arena
  - copy engines vs zero-copy SM loads
  - DDR4 bandwidth shared with CPU expert kernels
model_features:
  - MoE top-6 of 384 with CPU-resident cold experts
  - router predictable one layer ahead
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: PCIe
related:
  - predictive-expert-prefetch
  - dram-contention-ceiling-host-expert-streaming
  - predict-confirm-kill-lever-budget
  - adaptive-gpu-expert-cache
  - cpu-gpu-split-of-ram-resident-experts
  - expert-deferral-one-layer-late
  - miss-burst-adaptive-swap-budget
  - overlapped-expert-cache-swap-timing
  - prefill-expert-streaming-staging-buffers
  - tiered-expert-placement-vram-ram-nvme
  - perturbation-slope-binding-resource
projects:
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: caught 35-54% of the CPU's picks (CPU busy 12.2 -> 6.3-10.4 ms/token) but decode fell 33.1
      -> 25.3 (m=1) / 22.2 (m=2) tok/s, and 37.4 -> 28.3 / 20.7 with --defer-rank 3; 2x3090, 3K
      prompt
  - project: other:project-maya
    status: default
    date: 2026-11-02
    result: "+11% decode from adaptive on/off streaming (mostly undoing Maya's own v1.1.18 regression);
      #360 +7-9% prefill at 8.5K and 28K tokens with identical outputs"
  - project: dsx
    status: planned
    date: 2026-11-02
    result: "not run; expected at most ~0.5 ms/token from the swap test and up to ~5-8% on dsx's ~530
      tok/s prefill from #360's idea"
lineage:
  origin: "Expert prefetch/streaming to the GPU is a published family: Pre-gated MoE (ISCA '24),
    MoE-Infinity, ProMoE, HOBBIT, AdapMoE; Fiddler argues for computing on the CPU instead of
    copying. The adaptive A/B gate is Project Maya's (mw00 / @PeasantSmith). dsx's DSX_PREFETCH
    design (pick kernel after a one-layer-early router, copy into GPU0 prefetch slots, CPU skips
    tagged picks) was built by the dsx Dev 4 session and measured by Dev 1."
  credit:
    - Hwang et al. (Pre-gated MoE)
    - EfficientMoE (MoE-Infinity)
    - ProMoE authors
    - HOBBIT authors
    - PKU-SEC-Lab (AdapMoE)
    - Kamahori et al. (Fiddler)
    - mw00 / @PeasantSmith (Project Maya)
    - dsx Dev 1 and Dev 4 sessions
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2308.12066
    - https://arxiv.org/abs/2401.14361
    - https://arxiv.org/abs/2402.07033
    - https://arxiv.org/abs/2410.22134
    - https://arxiv.org/abs/2411.01433
    - https://github.com/EfficientMoE/MoE-Infinity/
    - https://github.com/PKU-SEC-Lab/AdapMoE
    - https://github.com/efeslab/fiddler
    - https://github.com/mw00/project-maya
    - https://github.com/ranggihwang/Pregated_MoE
---

## What it does

In a hybrid CPU/GPU MoE decoder, the experts that are not resident on a GPU are computed by the CPU from a RAM arena.
The PCIe link to the main GPU is idle for much of each token. The idea is to use that idle time to copy some of the
CPU's experts to the GPU just before they are needed, so the faster GPU computes them and the CPU's share shrinks.
It looks free on a link-time budget. dsx built it and it lost; Project Maya kept a version that turns itself off
wherever it does not pay.

## How it works

**dsx's DSX_PREFETCH (rejected).** Layer L+1's router is run early on layer L's expert input (`DSX_PREGATE=1`), which
finds 71% of the CPU's eventual picks in its top-8. A pick kernel chooses the m best predicted CPU-resident experts
per layer (m = 1-3); a third stream copies them from the mapped pinned arena into a ring of prefetch slots on GPU0
(zero-copy SM loads plus a repack into the GPU's layout); the expert table entry is swapped and the picks are tagged
so the CPU skips exactly those. The dump that justified it (3,000-token prompt, 500 decode tokens): CPU picks were
20.6% of all picks, 48.1 per token; m=1 would catch 36.4% of them at 34.7 copies per token with 49.5% wasted, m=2
53.7% at 61.0 copies with 57.7% wasted. The link budget at m=2 was ~61 x 7.4 MB = 450 MB per token, about 18 ms of
GPU0 link time inside a ~31 ms token, with ~14 GB/s of extra DRAM reads next to the CPU's.

**Maya's adaptive gate (#329).** Instead of a fixed choice, the engine times 8-token stretches with and without
streaming missed experts over PCIe and disables streaming wherever whole tokens are not at least 3% faster. It is an
online A/B of "CPU computes" against "copy and GPU computes", per stretch. Maya's open #360 applies the same idea to
prefill: keep expert copies running while the host waits for routing.

## Why it fits the hardware and the model

The idea assumes the link is the only shared resource. It is not. Every byte copied to the GPU is also a DRAM read,
and in dsx the CPU's expert kernels already read DRAM at 30-37 GB/s while they run. The copies also cost GPU0 SM time
when done as zero-copy loads and repack grids, and with expert deferral GPU0's own work (~20.6 ms per token, against
4.3 ms of CPU wait) is the binding resource. So copying helps only when the CPU is the critical path and DRAM has
spare bandwidth, and only with copy engines (`cudaMemcpyAsync`), not SM loads. Router predictions one layer ahead
are good enough to catch half the CPU's picks but waste about half the copies.

## Results

| Who | Setup | Result |
|---|---|---|
| dsx | 2x3090 + DDR4, T16 IQ4_NL, 3K prompt, no deferral | 33.1 tok/s off -> 25.3 (m=1) / 22.2 (m=2) |
| dsx | same, `--defer-rank 3` | 37.4 off -> 28.3 (m=1) / 20.7 (m=2) |
| dsx | CPU side | CPU busy 12.2 -> 6.3-10.4 ms/token; the CPU's remaining experts ~20% slower from DRAM contention |
| dsx | quality | decode KL 0.2082 off vs 0.2048 at m=2 (unaffected) |
| Maya #329 | its own CPU/GPU MoE engine | +11% decode |
| Maya #360 | prefill, 8.5K and 28K tokens | +7-9%, identical outputs |

dsx did not adopt Maya's gate for decode because dsx streams no experts during decode after this result. A
sub-agent suggested applying the #329 method to the adaptive cache's swaps (~70 MB per token, also DRAM reads
competing with the CPU) by testing 4 and 0 swaps per token interleaved; dsx had only compared 8 against 16 swaps
(within +-1 tok/s) and expected at most ~0.5 ms from it. For #360 the same read-out estimated up to ~5-8% on dsx's
~530 tok/s prefill if GPU0's link sits idle during attention, routing and the shared expert, to be settled by an nsys
trace of the copy engine across one prefill layer.

The same Maya release post listed other items the sub-agent checked against dsx: experts copied into RAM instead
of read from disk through mmap (`--mmap-experts off`, +111%), a prefill chunk of 8192 (5.5x prompt speed), DSpark
speculation (+37%) and the 1.6-bit Maya-XS quant (+29%). dsx already had the RAM arena and 4K chunks, and DSpark had measured a loss in dsx (verify windows of
2, 3 and 4 tokens cost 1.55, 2.08 and 2.34 decode steps).

## Tradeoffs and pitfalls

- The budget that approved DSX_PREFETCH counted link time only. FINDINGS 8d already implied all four failure reasons:
  the copies' SM loads and repack ran on GPU0 during attention (the binding resource with deferral); about half the
  copies were wasted; the bytes per layer exceeded what the attention window moves at ~23 GB/s; and the CPU's
  remaining experts slowed ~20% from DRAM contention.
- The rule dsx adopted afterwards (memory `budget-before-lever`): no lever is built without a per-token budget from
  measured numbers (DRAM bytes via `perf uncore_imc_free_running` counters, PCIe GB/s per GPU, GPU0 SM time per stage,
  CPU core time), a predicted gain, one confirming measurement and a kill criterion, all written first; prior work on
  offload and prefetch gets read before an offload lever is built; copies go on copy engines, never zero-copy loads on
  GPU0's SMs during attention.
- An L3 prefetch on the CPU side (read the next layer's 1-3 predicted CPU experts into cache) also failed in dsx:
  29.3 tok/s with 1, 27.4 and 25.1 with 2 and 3, because the extra pass (~6.5 ms per token per expert) delays the
  next layer's real work.
- Maya's +11% mostly undid its own earlier regression, so it is not evidence that streaming wins on a well-tuned
  engine; it is evidence that an on/off gate protects against the case where it loses.
- Any revival in dsx needs copy engines, confidence-thresholded copies, and a budget showing GPU0's SMs are not the
  bottleneck.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference](<https://arxiv.org/abs/2308.12066>)
- [MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache](<https://arxiv.org/abs/2401.14361>)
- [Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models](<https://arxiv.org/abs/2402.07033>)
- [ProMoE: Fast MoE-based LLM Serving using Proactive Caching](<https://arxiv.org/abs/2410.22134>)
- [HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference](<https://arxiv.org/abs/2411.01433>)
- [EfficientMoE/MoE-Infinity](<https://github.com/EfficientMoE/MoE-Infinity/>)
- [PKU-SEC-Lab/AdapMoE](<https://github.com/PKU-SEC-Lab/AdapMoE>)
- [efeslab/fiddler](<https://github.com/efeslab/fiddler>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [ranggihwang/Pregated_MoE](<https://github.com/ranggihwang/Pregated_MoE>)

## Related techniques

- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<../moe/predictive-expert-prefetch.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<./dram-contention-ceiling-host-expert-streaming.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<../moe/expert-deferral-one-layer-late.md>)
- [Miss-burst adaptive expert swap budget](<../moe/miss-burst-adaptive-swap-budget.md>)
- [Overlapping expert-cache swaps with the decode step](<../moe/overlapped-expert-cache-swap-timing.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<../prefill-batching/prefill-expert-streaming-staging-buffers.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)
- [Perturbation slopes to find the binding resource (issue vs latency vs bytes)](<../methodology/perturbation-slope-binding-resource.md>)

<!-- END GENERATED REFERENCES -->
