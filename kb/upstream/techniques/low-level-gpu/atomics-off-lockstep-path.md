---
id: atomics-off-lockstep-path
name: Keep global atomics and work claims off the lockstep warp
category: low-level-gpu
secondary_categories:
  - moe
  - gemm-gemv
summary: A global atomic issued by a thread the rest of the CTA waits on stalls every warp for a
  full L2 round trip, so dynamic work claims, counters and credits go on a warp that is not in
  lockstep with the others, with the result prefetched one step ahead; and ptxas's automatic warp
  aggregation of a lane-0 atomicAdd adds a shuffle the producer waits on, which an always-zero
  tid>>20 term in the address (or inline PTX atom) prevents.
hardware:
  - H200 (sm_90a)
hardware_features:
  - global atomics (ATOMG) at L2 latency
  - ptxas warp-aggregated atomics (VOTE/POPC/SHFL)
  - warp-specialized producer/consumer rings
model_features:
  - MoE expert units claimed from a global work queue
  - per-CTA lateness that depends on routing
models:
  - Muse Spark challenge model (decode_layer and MoE boards)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - dynamic-chunk-claiming-attention
  - stream-k-and-tile-stealing
  - cta-contiguous-weight-ranges
  - warp-specialized-attention-producer
  - mbarrier-ring-protocol
  - per-block-partials-instead-of-contended-atomics
  - sync-primitive-edge-cost-microbenchmarks
  - in-kernel-globaltimer-phase-stamps
  - async-pdl-race-bug-classes
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-29
    result: "Work stealing with the claim on thread 0 of the lockstep producer: d1 / v1 / d16 end 21.28
      / 61.62 / 63.02 -> 24.16 / 65.95 / 67.66 us (D = 1 pool unit) and 24.85 / 66.54 / 68.27 us (D
      = 2); every CTA got about 1 us later, the fastest included"
  - project: muse-kernel
    status: default
    date: unknown
    result: Prefetch-one-ahead claim pattern in the mixed MoE kernel; not separately timed
  - project: muse-kernel
    status: planned
    date: 2026-11-03
    result: De-aggregation port expected at most +0.1% for the team (bobrenjc93's whole SASS audit, of
      which this was one part, gave +1.5% on the MoE board, 346 -> 299 instructions per stage)
lineage:
  origin: The lockstep rule (invariant 5) is original to the project's Muse team, written after its
    own work-stealing attempt lost on 2026-10-29. The warp-aggregation fix (tid >> 20 address term)
    is bobrenjc93's, from his OKC write-up section 4.1. Warp-aggregated atomics as a compiler
    transformation are described in NVIDIA's CUDA Pro Tip blog.
  credit:
    - the project's Muse team (Muse Supervisor decode-wf okctl probes)
    - bobrenjc93 (OKC team)
    - NVIDIA (warp-aggregated atomics write-up)
  confidence: high
  source_urls:
    - https://bobrenjc93.github.io/explanations/okc-kernels/
    - https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/
    - https://github.com/bobrenjc93/explanations/commit/e4850a46
---

## What it does

Persistent and warp-specialized kernels often claim work dynamically: a thread does `atomicAdd(queue, 1)` to get the
next unit, then broadcasts it. If the thread that claims is also the one every other warp waits on (the single
producer that issues the next TMA refill, or thread 0 before a CTA barrier), the whole CTA waits for the atomic's
round trip to L2, about 1 us under load on H200 per the team's measurements. That cost lands on every CTA, including
the fast ones the dynamic scheme was supposed to help.

Two rules follow. First, put claims, counters and credits on a warp that nothing waits on in lockstep, and issue each
claim one step ahead so its value is ready when needed. Second, check that ptxas has not rewritten a lane-0 atomic
into a warp-aggregated sequence that puts a shuffle on the waiting warp's path.

## How it works

**Prefetch the claim a step ahead.** The mixed MoE kernel keeps the next claim in flight:

```cpp
const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);   // use the claim fetched last time
const int v = poolBase + cl;
if (v >= nSall) { exh = true; pend = -2; return -1; }
pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill
```

The atomic's latency then overlaps one unit of streaming. Invariant 5 in MODEL.md states the check for every design:
"name the thread that waits on each atomic".

**Stop warp aggregation.** For `if (lane == 0) item = atomicAdd(queue, 1);` followed by a `__shfl_sync` broadcast,
ptxas can see that the address is warp-uniform and emit a warp-aggregated atomic: a `VOTE` to find active lanes,
`POPC` to count them, one `ATOMG`, then a `SHFL` to hand each lane its offset. bobrenjc93 found that the shuffle after
the aggregate stalled the producer for a full round trip. Making the address look non-uniform keeps a plain `ATOMG`:

```cpp
item = gridDim.x + atomicAdd(queue + (threadIdx.x >> 20), 1);   // threadIdx.x >> 20 is always 0
```

The compiler cannot prove `threadIdx.x >> 20` is zero for all lanes, so it does not aggregate. Inline PTX
`atom.global.add` is the alternative; the team already used that form at another site in moe_reader.cu.

## Why it fits the hardware and the model

The Muse MoE kernels stream expert weights through a ring fed by one producer warp per CTA. At small token counts
(decode at T = 1..16), per-CTA lateness is 2-3 us at the end of a phase and is systematic: the same CTAs are late run
after run (even/odd-run correlation 0.92-0.99), and the late set changes with the routing. That made dynamic tails look
attractive, but any dynamic scheme adds an atomic, and on the lockstep producer that atomic costs more than the tail it
fixes. The team instead rebalanced statically with cost tables tuned on end-to-end time.

## Results

| change | conditions | result |
|---|---|---|
| work stealing, claim on thread 0 of the lockstep producer (OKC_WSDYN, D = 1 / 2 tail units per CTA) | H200, fused MoE, d1 / v1 / d16 end time, cold L2, judge routing | 21.28 / 61.62 / 63.02 -> 24.16 / 65.95 / 67.66 us (D = 1) and 24.85 / 66.54 / 68.27 us (D = 2); predicted -1 to -2 us |
| bobrenjc93 SASS audit (aggregated atomics, per-stage address and descriptor rebuilds, combine-path local stacks) | H200, MoE board | +1.5%, wgmma loop 346 -> 299 instructions per stage |
| de-aggregation port to the team's MoE | estimate | at most +0.1%; listed as a trivial port, not yet measured |

The work-stealing numbers also include a second cost: claimed units needed an x (activation) reload.

## Tradeoffs and pitfalls

- A dynamic tail must respect three other team invariants at once: the memory-walk rule (each CTA on its own distant
  range, see [cta-contiguous-weight-ranges](<./cta-contiguous-weight-ranges.md>)), the code-layout cost of any added code, and this one. The single attempt
  that put the claim on the lockstep producer lost at small T.
- Polling granularity is not the issue: removing `__nanosleep` from the readiness polls changed nothing (21.90 vs
  21.94 us at d1). The ~1.1-1.6 us release latency of a cross-CTA credit is memory latency.
- The `tid >> 20` trick depends on ptxas's current analysis; check the SASS for VOTE/POPC/SHFL around the ATOMG after
  every toolchain upgrade.
- Prefetched claims can overshoot the pool; the code must handle a claim past the end (`exh`, `pend = -2`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Ten days of kernel optimization for the Muse Spark Open Kernel Challenge](<https://bobrenjc93.github.io/explanations/okc-kernels/>)
- [CUDA Pro Tip: Optimized Filtering with Warp-Aggregated Atomics | NVIDIA Technical Blog](<https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/>)
- [bobrenjc93/explanations](<https://github.com/bobrenjc93/explanations/commit/e4850a46>)

## Related techniques

- [Dynamic key-chunk claiming from an atomic counter in attention](<../attention-kernels/dynamic-chunk-claiming-attention.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [Per-CTA distant contiguous weight ranges beat all CTAs sweeping one window](<./cta-contiguous-weight-ranges.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<./warp-specialized-attention-producer.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [Per-block / per-warpgroup partial buffers instead of contended float atomics](<./per-block-partials-instead-of-contended-atomics.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<../methodology/sync-primitive-edge-cost-microbenchmarks.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<../methodology/in-kernel-globaltimer-phase-stamps.md>)
- [Async/PDL race bug classes that pass weak judges](<./async-pdl-race-bug-classes.md>)

<!-- END GENERATED REFERENCES -->
