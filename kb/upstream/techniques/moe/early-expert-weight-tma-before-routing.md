---
id: early-expert-weight-tma-before-routing
name: Early expert-weight streaming before routing finishes
category: moe
secondary_categories:
  - low-level-gpu
  - prefill-batching
  - launch-fusion
summary: In a persistent W4A16 MoE kernel at batch 1-8, a dedicated warp reads topk_ids, derives
  this CTA's first work units from the touched-expert mask, and issues their weight TMAs
  (cp.async.bulk into the stage ring) before the routing prologue, barrier setup and work claiming
  finish, so the ~2 us start-up gap before the first weight byte overlaps with routing; later
  early-start variants (claim-ahead, weights during gather, early notification, preload before
  readiness) all lost.
hardware:
  - H200 (sm_90a)
hardware_features:
  - TMA cp.async.bulk with mbarrier complete_tx
  - mbarrier expect_tx
  - __match_any_sync / __ballot_sync / __reduce_or_sync
  - PDL griddepcontrol.wait
  - prefetch.global.L2
model_features:
  - MoE top-8 of 256 experts
  - few touched experts at batch 1-8 (one skinny job per expert)
models:
  - Muse Spark challenge model (decode_layer, muse_moe_w4a16)
bottleneck: latency/launch
related:
  - pdl-weight-preload-before-wait
  - one-warp-routing-prep-overlapped-with-pdl
  - prebuilt-per-expert-tma-descriptors
  - token-count-bucketed-expert-kernels
  - l2-prefetch-from-preceding-kernel-or-comm-wait
  - l2-weight-prefetch-into-idle-bubbles
  - async-pdl-race-bug-classes
  - tma-copy-granularity-cost
  - fused-moe-combine-finalize
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "Inherited from vjeux's kernel: FINPF bs1 +2.5 / +3.5%, TINY2 +2.0-2.5% (vjeux's numbers);
      our own early-start variants rejected: claim-ahead 5-8% slower at bs1-16, co-resident
      GEMM1+GEMM2 bs16 168 vs 141 us, weights during gather -0.14..-0.69%"
lineage:
  origin: vjeux/okc-2026 muse_moe_w4a16.py (Christopher Chedeau, Apache-2.0) for FAST1 / FINPF /
    TINY2; per-batch-size MoE builds from keell0renz's LESSONS section 3; the rejected early-start
    variants are the project's Muse team's own experiments.
  credit:
    - vjeux (Christopher Chedeau)
    - keell0renz
    - Muse kernel team (Dev 4 timestamps; hj Codex lanes cta2 / bytes / alygg / d16moe)
  confidence: high
  source_urls:
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://github.com/vjeux/okc-2026
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

At batch 1 the Muse W4A16 MoE kernel is a stream of about 76 MB of expert weights through TMA into shared memory.
Dev 4's microbenchmark showed the raw TMA pattern itself runs at 3.7-4.2 TB/s, and that the kernel's excess over a pure
stream at bs1 was about 2.2 us before the first byte (routing plus the work-queue claim), about 2 us of slower
streaming, and about 0.9 us of compute tail. The first of those is pure start-up: the CTAs cannot issue their first
weight copies until routing has built the expert lists and each CTA has claimed its unit.

FAST1 removes that gap for tiny batches. Because at M <= 8 every touched expert is one skinny job in expert order, a
CTA's first units follow from the set of touched experts alone. One warp reads `topk_ids`, builds that set, and issues
the first one to three units' weight TMAs before the rest of the CTA has finished routing and barrier setup. FINPF does
the same for the finalize: the final item's `topk_w` and positions are loaded before the barrier. Dedicated "tiny"
builds per batch size carry these defines.

## How it works

The code is in the `FAST1_ON` block of the MoE CUDA source in our submitted decode file (L5726-5800), enabled when
`OKC_FAST1 > 0 && OKC_TINY && OKC_USE_TMA`:

1. The last warp of the CTA (`tid >= NT - 32`) takes the job. With `OKC_F1EARLY`, its lanes issue the `topk_ids` loads
   first (at most 64 entries in tiny builds, two per lane), and lane 0 initializes the mbarriers while those cold loads
   are in flight (the inits used to wait behind them).
2. Each lane maps its ids to local experts (`e - p.lo`, dropping ids outside this rank's range) and sets bits in a
   32-bit mask; `__reduce_or_sync` gives the touched-expert mask `m`.
3. The static part of the unit schedule is computed from `popc(m) * RB_A` units minus the dynamic pool tail, split
   evenly over `gridDim.x` CTAs (`muldiv_g`), so each CTA knows its first `n = min(OKC_FAST1, v1 - v0)` units without any
   global claim.
4. Lane 0 issues, for each of those units, `mbarrier.arrive.expect_tx` on stage barrier i and a
   `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` from the expert's weight unit
   (`p.wAu + (e * RB_A + unit) * UNIT_BYTES`) into ring slot i, then records `S.preissued = n`. The normal producer path
   later skips those units.
5. With `OKC_SPLIT` (the "mid" builds where an expert can hold more than one job), the warp instead counts entries per
   expert with `__match_any_sync` + `atomicAdd` into shared `fcnt`, converts counts into jobs per expert
   (`ceil(c / 8)`), takes an inclusive warp prefix (lane = expert), and finds each early unit's expert with a ballot.
6. In parallel, all threads `prefetch.global.L2` every token row of `x`, so the skinny jobs find activations in L2.

FINPF (`OKC_FINPF`, set in the tiny builds via `MOE_TINY_DEFINES += ("@moe_helper0", "-DOKC_FINPF=1")`) loads the final
item's `topk_w` and positions before the barrier and batches the sum-of-squares and `ybuf` loads. TINY2 is a second tiny
build (`MOE_TINY2_DEFINES`, L6343) with a different stage/ring configuration; `_COMPOSE_SMALL_DEFS[8]` and `[16]` pick
per-batch defines, and later edits set `OKC_FAST1=1` for some shapes. keell0renz's lessons recommended a separate MoE
build for every scored batch size, worth "several % per shape".

## Why it fits the hardware and the model

TMA bulk copies are issued by one thread and complete on an mbarrier, so a single warp can start the weight stream
with almost no work. At batch 1 with top-8 routing, only 8 of 256 experts are touched and each expert is one job, so the
schedule is a pure function of the touched set; there is nothing to wait for except `topk_ids`. At large batch the
schedule depends on per-expert token counts and dynamic claiming, the start-up is amortized over a much longer stream,
and the trick buys nothing.

## Results

| Variant | Result | Conditions | Status |
|---|---|---|---|
| FINPF | bs1 +2.5 / +3.5% | vjeux's measurement on his kernel | present in our file |
| TINY2 build | +2.0-2.5% | vjeux's measurement | present |
| Separate MoE build per scored batch size | "several % per shape" | keell0renz LESSONS section 3 | present (`_COMPOSE_SMALL_DEFS`) |
| FAST1 itself | not separately timed in our notes | inherited | present |
| Claim the next item 2-4 stages early + L2-prefetch its first two stages | 5-8% slower at bs1-16, neutral at 128/256; TMA latency rose to 2.8 us | Dev 4, H200, 2026-10-23 | rejected |
| Co-resident GEMM1 + GEMM2 CTAs (GEMM2 loads its first item during GEMM1) | bs16 168 vs 141 us | Dev 4 | rejected |
| WGS weights started during the activation gather | -0.158 / -0.136% (M128 / M256) with one copy, -0.687 / -0.446% with three | hj, bit-exact, no spills | rejected |
| Early dependent-finalizer notification (launch_dependents moved from G2 to G1) | -0.153 / -0.631% at M16 / M32 | hj | rejected |
| M1 entry-wide L1 sector prefetch (CCTL) of the 8 KiB input / raw post-norm vector | factor 0.99183 / 0.99070 (about -0.8% / -0.9%) | hj, bit-exact, 141 regs, no spill | rejected |
| M128 consumer preload before activation readiness | -0.70% (separate waits), flat -0.04% (joined) | hj | rejected |
| Phase-B first-group dequant before readiness (M256) | -0.1465% (NTT<=4), -0.0761% (NTT<=8) | hj | rejected |

Dev 4's per-stage globaltimer stamps (0.256 us resolution) explain why mid-kernel early starts fail: a new item's first
stage takes about 3.8 us against 2.2 us at steady state (1-1.5 us of consumer wait per item boundary, about 10% at
bs8), but issuing earlier only adds TMA contention. At bs1 the start-of-kernel burst (128 CTAs x 3 stages = 17 MB at
once) makes the first stage land 4.6 us after issue, so the gain is at kernel start, not at item boundaries.

## Tradeoffs and pitfalls

- Only the kernel-start gap is worth closing. Every attempt to start work earlier at item boundaries or before
  activation readiness lost, because extra in-flight TMA raised latency (2.2 -> 2.8 us) and startup work cost more than
  the removed wait. The traps file says not to repeat threshold, prefetch-depth or barrier-placement retunes of these.
- Loads of predecessor outputs after `griddepcontrol.wait` must not be `__ldg` / `ld.global.nc`. The FAST1 path reads
  `topk_ids` with `__ldg` after the PDL wait; Madhavan113's notes and the vLLM Kimi K3 post report ptxas hoisting such
  reads above the wait, which fails only on the first replay after graph capture. Use `__ldcg` (no cost).
- The early warp must initialize barriers and `fence.mbarrier_init` / `fence.proxy.async` before issuing TMAs on them.
- The pre-issued units must be skipped by the normal producer, or they are loaded twice; the `S.preissued` count is
  the handoff.
- Per-batch builds multiply compile and test cost; the hj harness compiled a separate define set per scored shape.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [One-warp/one-block routing prep overlapped with the PDL wait](<../launch-fusion/one-warp-routing-prep-overlapped-with-pdl.md>)
- [Prebuilt per-expert TMA descriptors](<../low-level-gpu/prebuilt-per-expert-tma-descriptors.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Targeted L2 prefetch issued inside a light kernel or during all-reduce waits](<../low-level-gpu/l2-prefetch-from-preceding-kernel-or-comm-wait.md>)
- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<../low-level-gpu/l2-weight-prefetch-into-idle-bubbles.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [Bulk/TMA copy granularity: small copies and row-granular gathers are expensive](<../low-level-gpu/tma-copy-granularity-cost.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)

<!-- END GENERATED REFERENCES -->
