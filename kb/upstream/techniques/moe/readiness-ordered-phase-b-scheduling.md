---
id: readiness-ordered-phase-b-scheduling
name: Readiness-ordered down-projection (phase-B) scheduling in a persistent MoE kernel
category: moe
secondary_categories:
  - launch-fusion
summary: In a persistent two-phase MoE kernel, order each CTA's down-projection (phase-B) units by
  when their gate/up (phase-A) inputs are predicted to finish, or issue gate/up tiles a few experts
  ahead (FlashInfer group_hint, DeepGEMM L1 warmup waves), so the down-projection producer does not
  spin on completion flags; FlashInfer measured +3% to +19% on H200, but the Muse kernel team's
  K-stage reorderings lost 0.6-2.1%.
hardware:
  - H200 (sm_90a)
hardware_features:
  - persistent CTAs with TMA weight producers
  - global completion counters (red.release / ld.acquire)
  - warp-specialized producer/consumer warpgroups
model_features:
  - MoE with gate/up (FC1) then down (FC2) per expert
  - W4A16 NVFP4 experts
  - small-to-medium token counts (8-256)
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
bottleneck: latency/launch
related:
  - persistent-two-phase-single-launch-moe
  - cohere-moe-megakernel
  - hazy-paged-smem-megakernel
  - moe-last-wave-tail-splitting
  - stream-k-and-tile-stealing
  - heaviest-first-atomic-moe-work-queue
  - producer-warp-load-ownership
  - skinny-moe-weight-ring-tuning
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-11-01
    result: predicted per-job K-stage rotation -2.14% / -1.54% at M128 / M256; ready-first permutation
      by the weight warp with one CTA mailbox -0.87% / -0.61%
  - project: muse-kernel
    status: rejected
    date: 2026-11-01
    result: readiness-ordered phase B -.2857%
lineage:
  origin: FlashInfer SM90 MegaMoE (group_hint, TUNING.md), DeepGEMM Mega MoE scheduler
    (get_num_l1_warmup_waves), Mirage Persistent Kernel (ready-first workers), Cohere's decode
    megakernel (tuned wave order)
  credit:
    - FlashInfer (flashinfer-ai)
    - DeepSeek (DeepGEMM)
    - CMU Mirage project (MPK, Cheng et al.)
    - Cohere
    - HazyResearch
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2512.22219
    - https://cohere.com/blog/megakernels
    - https://github.com/HazyResearch/Megakernels
    - https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh
    - https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/moe_ep/kernel_src/sm90/pull_style_cutedsl_megakernel/TUNING.md
---

## What it does

A persistent MoE kernel that runs gate/up (phase A, FC1) and down (phase B, FC2) in one launch has a dependency
across CTAs: a down-projection unit for expert e can only start once every gate/up tile that feeds it is written and
published. If each CTA walks its phase-B list in a fixed order, its weight producer often stops at a unit whose inputs
are still being computed by another CTA and spins on the completion flag, while other units in its list are ready.
Readiness ordering changes what runs first so the producer finds ready work.

## How it works

The outside designs:

- **FlashInfer group_hint (SM90 MegaMoE).** With one wave of FC1 tiles per scheduler group, each expert's FC2 tiles
  were handed out right behind its own 48 FC1 tiles, and the FC2 activation TMA producer spent ~25% of its time
  spinning on `fc1_done`. Issuing FC1 tiles for a group of about 6 experts (`group_hint` 264 = 2 x 132 SMs) before any
  of their FC2 tiles keeps a lag of about two waves and removes the spin.
- **DeepGEMM Mega MoE.** Computes in closed form how many L1 (gate/up) waves must run before the first L2 (down) task
  can start without deadlock (`get_num_l1_warmup_waves`), runs those, then alternates L1 and L2 tasks and issues an L2
  task only after all its L1 tasks are claimed.
- **Mirage MPK.** Workers run ready tasks first and block only when nothing is ready (scheduler overhead 0.28%).

The Muse kernel team's mapping (M1 in moe-stall-1101.md) avoided dynamic claims, because dynamic pools and work
stealing had already lost +7 to +17 us on this kernel:

1. **Static:** when `route()` builds each CTA's phase-B list, sort it by the cost model's predicted finish time of
   the phase-A units that feed each unit, earliest first.
2. **Local probe:** before committing ring slots, the weight producer probes, non-blocking, the `doneAs` counters of
   stage 0 for its next 2-3 statically owned phase-B units, starts the first ready one (falls back to list order if
   none is) and passes the choice to the consumers through a small shared-memory descriptor. Each CTA keeps exactly
   its own units.

## Why it fits the hardware and the model

On H200 with 132 SMs, phase-A list ends are skewed across CTAs by 1-7 us, so a fixed phase-B order can wait on the
latest A unit first. Reordering costs nothing in bytes; it only helps if waits on phase-A flags are a real share of
phase-B time. At the token counts where FlashInfer measured gains (8-256 tokens per bucket) the FC2 producer's wait
was ~25% of its time. If the measured wait is under ~2 us per CTA, the research note says to skip this.

## Results

| source | conditions | result |
|---|---|---|
| FlashInfer group_hint (external) | H200 at 1980 MHz, same-node A/B | pt16 +12.9%, pt64 +10.4%, pt128 +14.1%, pt256 +4.6%; blockwise bw32 +18.3%, bw256 +19.2%; geomean +3.70% over all buckets |
| Cohere megakernel (external) | H100, 30B MoE top-8 of 128 | tuned per-batch wave order beat interleaved order by 1-4% and "attention first" by 7-19% |
| Muse kernel, predicted per-job rotation of phase-B K-stages | H200, W4A16 WGS core, M128 / M256, run 1101-141930 | -2.14% / -1.54% |
| Muse kernel, 16-credit snapshot + ready-first permutation by the weight warp, one CTA mailbox | H200, four pads, 16 cases, 3x20 reps, 40 gates, 96 regs, no spills, run 1101-160519 | -0.87% / -0.61% |

Both measured variants reordered K-stages within the existing core. Whole-unit readiness ordering (the static sort in
step 1) was not measured; the traps file lists it as a separate unmeasured schedule. The neighbouring FlashInfer idea,
publishing phase-A completion from a spare warp (`fc1_store_offload`, +6% to +23% on 4x H200), was ranked M2 in the
same note (its bottom line quotes +10% to +23%; the per-bucket table runs from +6..+8% at bw1024-4096 to +21..+23% at
bw512). The Muse kernel's `wgs_flush` published phase-A results about one stage late: it runs inside the next
segment's first stage at code group `OKC_WGSFCI = 3`, does a warpgroup `bar.sync` before its `red.release`, and the
release puts a MEMBAR on warp 0. The note's own estimate for the M2 port was 1-3 us at 256 tokens, not FlashInfer's
10-20%.

The same note ranked the other ways to keep the weight stream fed while phase-B inputs are late, all unbuilt at the
time: publish `doneAs` from a 19th warp (it fits at 96 registers, since 18 warps put at most 5 on one SMSP and
5 x 96 x 32 = 15,360 of 16,384 registers); two CTAs per SM, each with its own weight ring (Humming's small-M choice);
split only the last wave (FlashInfer's tail-split port measured -9% to -25% time at 1,024-32,768 tokens, see
[moe-last-wave-tail-splitting](<./moe-last-wave-tail-splitting.md>)); one readiness word per job with XOR parity and no reset (DeepGEMM Mega MoE
`L2KBlockDependency`); and shared-memory pages instead of fixed ring slots (Hazy megakernels).

**Muse decode layer (Nov 1, 2026).** FlashInfer's group_hint readiness ordering (reported +3-19% there) lost .2857% in the decode layer, and FlashInfer's fc1_store_offload idea of publishing doneA from a spare warp (+10-23% there) was neutral (Screen .9979).

## Tradeoffs and pitfalls

- Each non-blocking probe is an L2 round trip (~0.5-1 us under load), so it must be issued well ahead.
- The cost tables that predict phase-A finish times mispredict some routings, so a static sort can move nothing.
- The consumers must learn the chosen order from shared memory rather than recompute it.
- Measure the phase-B wait clock (`BX_F`) first; the reordering only matters when the producer actually waits.
- The traps file rule: no further K-stage rotation, permutation or snapshot-only retunes of this pipeline.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs](<https://arxiv.org/abs/2512.22219>)
- [Cohere's North Mini Code Megakernel Serving Engine | Cohere](<https://cohere.com/blog/megakernels>)
- [HazyResearch/Megakernels](<https://github.com/HazyResearch/Megakernels>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/moe_ep/kernel_src/sm90/pull_style_cutedsl_megakernel/TUNING.md>)

## Related techniques

- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Cohere MoE decode megakernel (H100, batch 1)](<../launch-fusion/cohere-moe-megakernel.md>)
- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<../launch-fusion/hazy-paged-smem-megakernel.md>)
- [Last-wave tail splitting for MoE work items](<./moe-last-wave-tail-splitting.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [Heaviest-first atomic MoE work queue](<./heaviest-first-atomic-moe-work-queue.md>)
- [Which warps own operand loads: dedicated loader warps vs consumer-owned loads](<../low-level-gpu/producer-warp-load-ownership.md>)
- [Small-M skinny MoE weight-ring micro-tuning](<./skinny-moe-weight-ring-tuning.md>)

<!-- END GENERATED REFERENCES -->
