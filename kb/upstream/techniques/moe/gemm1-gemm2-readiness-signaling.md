---
id: gemm1-gemm2-readiness-signaling
name: Fine-grained GEMM1 -> GEMM2 readiness signaling inside one MoE launch
category: moe
secondary_categories:
  - launch-fusion
  - low-level-gpu
summary: Let down-projection (GEMM2) work start as soon as the gate/up (GEMM1) tiles it reads are
  finished, using per-tile bitmasks, per-expert or per-group counters, or one XOR-parity word per
  job, with a work queue that hands out all GEMM1 items before any GEMM2 item so the waits cannot
  deadlock.
hardware:
  - H200 (sm_90a)
  - B200 (sm_100a)
  - H20 (Humming's published numbers)
hardware_features:
  - red.or.release / red.xor.release / red.add.release.gpu
  - ld.acquire.gpu
  - fence.proxy.async.global
  - TMA (cp.async.bulk)
  - mbarriers
  - PDL (griddepcontrol)
  - global atomics
  - __nanosleep spin
model_features:
  - SwiGLU routed experts (GEMM1 = fused gate/up, GEMM2 = down)
  - MoE top-8 of 256, 32 local experts per EP8 rank
  - NVFP4 experts
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - persistent-two-phase-single-launch-moe
  - readiness-ordered-phase-b-scheduling
  - heaviest-first-atomic-moe-work-queue
  - monomoe-weight-major-persistent-moe
  - mirage-mpk-persistent-runtime
  - hazy-paged-smem-megakernel
  - graph-replay-safe-flags-and-dependency-counters
  - release-atomic-instead-of-threadfence
  - async-pdl-race-bug-classes
  - pdl-chain-vs-megakernel
  - in-house-persistent-megakernel-attempts
  - fused-moe-combine-finalize
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-11-01
    result: "Per-group flags v21: bs8 -4%, bs16 -4%, bs1 +1-2.6% (killed); single persistent v8 bs256
      411.5 vs 346.8 us (killed); FlashInfer store-server port -0.10/-0.38% and one-shot barriers
      -0.63/-0.49% at M128/M256 (rejected); XOR word flat (1.00003); per-expert-ready reader kept at
      16/32 tokens in the hj loop"
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: per-row-block credits +0.30%; per-expert release/acquire credits +0.51% for sliding and full
      decode32
lineage:
  origin: "FlashInfer SM90 NVFP4 MegaMoE (per-tile bitmask, GEMM1-first queue, fc1_store_offload store
    server); DeepGEMM Mega MoE (L2KBlockDependency XOR-parity word); Mirage static megakernel
    moe_experts.cuh (per-slot red.release counters, all W13 before W2); FlashMoE / FlashDMoE (last
    GEMM0 tile enqueues GEMM1 tasks); Humming PR #173 (per-expert FC1 -> FC2 readiness); MonoMoE
    (activation-scale cell as ready flag). Muse's per-group flags (v21) and per-expert-ready reader
    are the team's own builds."
  credit:
    - FlashInfer
    - DeepSeek (DeepGEMM)
    - Mirage project (CMU)
    - Osayamen Aimuyo (FlashMoE / FlashDMoE)
    - vLLM Humming authors
    - alygg77
    - Muse kernel team (Dev 4; hj Codex lanes)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2506.04667
    - https://github.com/HazyResearch/Megakernels
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/bytedance/flux
    - https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh
    - https://github.com/deepseek-ai/DeepGEMM/pull/316
    - https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/moe_ep/kernel_src/sm90/pull_style_cutedsl_megakernel/TUNING.md
    - https://github.com/flashinfer-ai/flashinfer/pull/4843
    - https://github.com/linkedin/Liger-Kernel
    - https://github.com/mirage-project/mirage
    - https://github.com/osayamenja/FlashDMoE
    - https://github.com/vllm-project/humming/pull/173
---

## What it does

A routed expert is two GEMMs: GEMM1 (gate and up, fused, then SwiGLU) and GEMM2 (down). GEMM2 for a token block needs
every GEMM1 output column of that block. The simple way to enforce that is a phase boundary: a separate launch, or a
grid-wide wait (`griddepcontrol.wait` under PDL, or a grid barrier in a persistent kernel). The boundary exposes the
tail of GEMM1: SMs that finished early sit idle while the last GEMM1 items drain. In the Muse MoE kernel that idle
tail measured 3-9 us before GEMM2 could start (bs8 4-9 us, bs16 3.5, bs32 4-7, bs128 7-9, bs256 about 10).

Readiness signaling replaces the phase boundary with a dependency per piece of work. Each finished GEMM1 tile
publishes a bit or a count; a GEMM2 item waits only for the GEMM1 tiles it actually reads, so GEMM2 for one expert can
overlap GEMM1 of others.

## How it works

The published designs differ in what they count and how they reset.

**Per-tile bitmask (FlashInfer SM90 NVFP4 MegaMoE).** One 64-bit mask per token block. Each finished GEMM1 N-tile does
`red.or.release.gpu` of bit `n` into `mask[block]`. The GEMM2 loader spins on `ld.acquire.gpu(mask) == all_ones`,
then issues its TMA load. W2 weights can be prefetched before the wait because they do not depend on GEMM1.

**XOR parity word that never resets (DeepGEMM `L2KBlockDependency`).** Each finished GEMM1 N-block does
`red.xor.release` of its bit into one 64-bit `l2_full_mask` per M block. The expected value alternates between
all-ones and zero with each ring generation (each launch), so nobody has to clear it. The loader caches the pending
mask and re-reads only while bits are still missing.

**Per-slot counters (Mirage static megakernel, `tasks/moe_experts.cuh`, PR #786).** A W13 item writes its MXFP8 SiLU
intermediate, does `bar.sync`, then a single thread does `red.release` on `CHQ[slot]`. The W2 loader does
`cnt_wait(CHQ + slot)`, then `fence.proxy.async.global`, then the TMA load. Mirage builds the routing table on every
SM from polled (token, k) pairs with ballot/popc instead of a global sort, and combines with a deterministic
one-writer sum (`allreduce_send` adds the k rows in fixed order). Its dynamic persistent-kernel variant uses event
counters whose `num_triggers` is computed from the shapes.

**Last tile enqueues the next phase (FlashMoE / FlashDMoE).** After each GEMM0 tile the block does a
`fetch_add(acq_rel)` on a tile counter; the block that completes the count writes the dependent GEMM1 tasks and
releases them through the queue head. The intermediate goes through global memory; GEMM1's output is signalled with
`nvshmem_putmem_signal_nbi` or system-scope flags with a bit flipped per epoch, and the combine multiplies by the
router probability and does a vector `red.add`. HazyResearch Megakernels' `Bar` is a counter tensor with `atomicAdd`
producers and `__nanosleep` spin consumers. Liger's `moe_fused_kernel` instead does an in-kernel radix sort and a
cross-CTA barrier.

**Activation scale as the flag (MonoMoE).** The FP8 activation-scale cell doubles as the ready flag (0.0 means not
ready), polled per expert.

**Store server (FlashInfer `fc1_store_offload`).** The epilogue warpgroup stages its tile in shared memory, writes a
mailbox, arrives on an mbarrier and moves on to its next tile. An otherwise idle warp waits on that mbarrier, issues
the TMA store, waits for its completion and only then does `red.add.release.gpu` on the readiness counter. The
consumer waits with 20-cycle sleeps, then `ld.acquire` plus `fence.proxy.async(.global)` before its TMA load. The win
comes from taking publication out of the epilogue's path to its next stage.

**Deadlock freedom.** Any scheme where an item spins on another item's output can deadlock if the spinning items
occupy every SM while the items they wait for have not been scheduled. All of these designs hand out work from one
atomic queue in which every GEMM1 (W13) item comes before any GEMM2 (W2) item, so by the time a GEMM2 item is
claimed, every GEMM1 item it could depend on has already been claimed by a running CTA. FlashInfer additionally
starts with an initial wave of GEMM1-only tasks.

**The async-proxy fence.** TMA reads go through the async proxy. Data written by ordinary (generic-proxy) stores in
another CTA is not guaranteed visible to a TMA load after a plain acquire; the reader must issue
`fence.proxy.async.global` after the acquire and before the TMA. FlashInfer PR #6225 fixed a missing fence of this
kind in MonoMoE.

**Muse v21 (own build, 2026-10-23).** GEMM1 counted finished items per route group in `done[group]` with a per-item
fence and relaxed `red` on consumer thread 0; GEMM2's producer spun until `done[group] == 64`, then
`fence.proxy.async` and TMA, with a PDL wait at exit. It was correct on all 11 cases.

## Why it fits the hardware and the model

The overlap is worth something only when the GEMM1 tail is large compared with the cost of publishing and acquiring.
At prefill-like sizes with many experts and uneven tiles the tail is long and published kernels report gains
(FlashInfer +6% to +23% per bucket on 4x H200 for the store server; Humming [#173](<https://github.com/vllm-project/humming/pull/173>) -5.7% to -11.5% on the FC1 -> FC2
chain at 8-128 tokens on H20, and DeepSeek-V4.1-Flash TPOT -8% together with #172).

At one or a few tokens per rank it is not. alygg77 measured on H200 that a per-expert ready counter costs about 0.9
us per publish + acquire, which cancels the benefit at 1-token batches: the cost of MoE tail items there is per-weight
NVFP4 decode, not MMA padding or waiting. The Muse batch-1 study found the same at the kernel level (counter barrier
0.92 us, last-arriver hand-off 1.35 us, empty PDL boundary 0.56 us on H200 at 132 CTAs).

Register and occupancy budgets matter on Hopper. A spare publishing warp must fit beside the wgmma consumers: in the
Muse port the 19th warp ran at 96 registers (5 x 96 x 32 = 15,360 of 16,384 registers per SM sub-partition). In v21
a 10th warp cost GEMM1 its second CTA per SM at NT4.

## Results

| Variant | Conditions | Result |
|---|---|---|
| v21 per-group flags, fence + relaxed red on consumer thread 0 | H200, Muse moe_w4a16, 8 seeds, fresh routings, vs v20 | bs8 -4%, bs16 -4%, bs1 +1-2.6%, bs128 +1%, others 0 |
| v21, GEMM1 counting only (GEMM2 ignores it) | same | bs8 -6.7%, bs16 -6%; `red.release` instead of fence: same; barrier alone without red: -0.5% |
| v21, release moved to an extra epilogue warp | same | bs8 -0.4%, bs16 +1.1%, bs1 +0.4%, but bs32 -8%, bs128 -12.5%, bs256 -17% |
| Handoff L1: GEMM2 waits per route group on counters (Dev 3, `dev3/handoff` ec9f610), Oct 26 | H200 fast path vs dab2, 20/20 correct | bs8 +5.6 us, bs16 +10.7 us slower, bs32 -0.8 us, bs1 and bs128 unchanged; predicted -2 to -4.5 us, so a sign miss; killed and kept out of the decode_layer bundle |
| v7-v8 single persistent launch with a coarse counter | H200 pod, same process vs v6 | bs1 41.6/41.5, bs16 151.5/149.8, bs32 192.3/209.2, bs128 325.5/276.7, bs256 411.5/346.8 us: killed |
| Full phase-A grid rendezvous fused into the reader GEMMs | H200, hj loop 1101-051921, bit-exact | -3.385% at M32; one publishing warp instead of nine still -3.039% |
| FlashInfer store server, as published | 4x H200 (FlashInfer's numbers) | +6 to +23% per bucket; the light in-epilogue variant neutral to -1..-2% |
| M2 store-server port (128-count publish mbarrier + 19th warp at 96 regs) | H200 | reusable mailbox -0.10/-0.38%, one-shot barriers -0.63/-0.49% at M128/M256: rejected |
| Per-expert completion credits | H200, hj loop (a11010519) | measured positive as a separate pipeline |
| M5 XOR readiness word | H200 | sixteen 4-bit counts in one 64-bit word 0.9995; two 24-bit words 1.00003 (flat) |
| Per-expert-ready reader | H200, hj loop, 16/32 tokens | kept as a local incumbent (alygg lane 1101-065144); later attempts to add early finalizers or early notification on it lost 0.15-5.7% |
| alygg77 per-expert ready counters | H200, d1/v1 | about 0 ceiling: ~0.9 us per publish + acquire |

Published reference points recorded alongside: FlashInfer MegaMoE H200 EP8 81 us at 1 token/rank and 219 us at 32
(about 1.1 and 2.3 TB/s, including NVLink); MonoMoE 18.5 us at m=1 and 62.7 us at m=8 (about 1.4 and 2.9 TB/s); the
Muse v11 kernel 36.2 us at bs1 (2.1 TB/s) and 169 us at bs32.

The Muse MoE design already had per-K-stage readiness (`doneAs[j*16+st] >= 8` gates each phase-B stage), so
DeepGEMM's per-K-block mask was new only in its encoding.

**Glue lineage (Muse decode layer, Nov 1, 2026).** glue kept per-first-GEMM-row-block release credits (+0.30%, the second GEMM acquires all 64 credits for its expert) and then per-expert release/acquire completion credits (+0.51%) for decode32, with the dependent finalizer resetting all 36 queue/credit words. A later per-G1-block flag variant with warp-coalesced polling lost (screen .9966).

## Tradeoffs and pitfalls

- **A fence on a consumer warp stalls the CTA.** In v21 the publishing fence ran on consumer warp 0, which delayed that
  warp's stage release, so the whole CTA stalled. `red.release` instead of fence plus relaxed red changed nothing.
  Publish from a warp that is not on the MMA pipeline's critical path, or not at all.
- **Extra warps cost occupancy.** A 10th warp broke 2 CTAs per SM at NT4 and lost 8-17% at bs32-256.
- **Missing `fence.proxy.async.global`** between the acquire and a TMA read of another CTA's generic stores is a real
  race (FlashInfer #6225 fixed one in MonoMoE).
- **Spin-sleep constant bug.** HazyResearch Megakernels declares `GMEM_SPIN_LOOP_SLEEP_NANOS = 20` as a bool, so the
  spin sleeps 1 ns.
- **Queue order is a correctness property.** All GEMM1 items must be claimed before any GEMM2 item, or a full grid of
  waiting GEMM2 items can deadlock.
- **Layout constraints of borrowed kernels.** FlashInfer's MegaMoE planner rejects shapes with 2 x intermediate >
  hidden, and its weight layout pads 8 bytes per 128-weight row (about 11% more HBM bytes).
- **Small batches do not repay it.** At d1/v1 per-expert counters are break-even at best (~0.9 us each). In the Muse
  kernel the idle tail at <= +1% on small shapes did not pay for the complexity; the stall sweep's next step was to
  measure the phase-B wait with `clock64` first and build the store server only if waits exceeded about 2 us per CTA.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashMoE: Fast Distributed MoE in a Single Kernel](<https://arxiv.org/abs/2506.04667>)
- [HazyResearch/Megakernels](<https://github.com/HazyResearch/Megakernels>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [bytedance/flux](<https://github.com/bytedance/flux>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh>)
- [Add various optimizations and Mega MoE benchmarks](<https://github.com/deepseek-ai/DeepGEMM/pull/316>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/moe_ep/kernel_src/sm90/pull_style_cutedsl_megakernel/TUNING.md>)
- [feat(moe_ep): add fused Hopper MXFP4 MegaMoE with autotuning](<https://github.com/flashinfer-ai/flashinfer/pull/4843>)
- [linkedin/Liger-Kernel](<https://github.com/linkedin/Liger-Kernel>)
- [mirage-project/mirage](<https://github.com/mirage-project/mirage>)
- [github.com/osayamenja/flashdmoe](<https://github.com/osayamenja/FlashDMoE>)
- [feat(grouped): allow opt-in expert ranges for pipelined MoE](<https://github.com/vllm-project/humming/pull/173>)

## Related techniques

- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Readiness-ordered down-projection (phase-B) scheduling in a persistent MoE kernel](<./readiness-ordered-phase-b-scheduling.md>)
- [Heaviest-first atomic MoE work queue](<./heaviest-first-atomic-moe-work-queue.md>)
- [MonoMoE weight-major persistent MoE monokernel](<./monomoe-weight-major-persistent-moe.md>)
- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<../launch-fusion/mirage-mpk-persistent-runtime.md>)
- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<../launch-fusion/hazy-paged-smem-megakernel.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<../launch-fusion/in-house-persistent-megakernel-attempts.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)

<!-- END GENERATED REFERENCES -->
