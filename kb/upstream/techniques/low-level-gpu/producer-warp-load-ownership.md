---
id: producer-warp-load-ownership
name: "Which warps own operand loads: dedicated loader warps vs consumer-owned loads"
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - moe
summary: "Decide whether operand loads are issued by dedicated producer warps (synchronized by named
  barriers or mbarriers) or by the warps that consume them; both directions were measured and each
  lost in a different setting: splitting a small GEMV's tile rows between two warps of a block on
  RTX 5090, and moving TMA and loads onto consumer warps on H200."
hardware:
  - RTX 5090 (sm_120)
  - RTX 3090 (sm_86)
  - H200 (sm_90a)
hardware_features:
  - named barriers (bar.sync id, count)
  - launch__occupancy_limit_barriers
  - cp.async
  - TMA
  - mbarrier
model_features:
  - "MoE: 384 routed experts + 1 shared, top-6, expert width 2304, hidden 5120 (DeepSeek V4.1)"
  - MoE W4A16 decode
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - warp-specialized-attention-producer
  - setmaxnreg-producer-consumer-register-split
  - cp-async-weight-staging-bytes-in-flight
  - littles-law-bytes-in-flight-weight-streaming
  - per-warpgroup-local-stage-sync
  - mbarrier-ring-protocol
  - launch-bounds-register-cap-occupancy
  - elect-sync-single-thread-issue
projects:
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: "RTX 5090 T16 decode GEMV (K1.5 gate/up, 6 picks): named barriers capped occupancy at 1
      block/SM (145 us per layer call); with __syncthreads t16d_gemv_3 21.0 -> 25.4 us (640 -> 535
      GB/s), layer call 60.3 -> 62.2 us; rejected"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: "H200: consumer-owned weight TMA +62.7 / +81.1 us at T128 / T256 (+55 / +71 us with every
      readiness check deleted); consumer-owned tiny-dense delivery +33 / +26 us at T1; direct
      activation loads 0.63-0.90x; direct activation fragments on the MoE board 10.8-27.5% slower;
      keep a producer warp"
lineage:
  origin: "original to the project's projects: the dsx T16 split was a dsx session's own experiment,
    the Muse results come from the hj automated Codex kernel loop and were distilled by the
    2026-11-02 traps audit; warp specialization itself is a known design (CUTLASS,
    FlashAttention-3)"
  credit:
    - dsx engine sessions (project contributors)
    - Muse hj loop (Codex workers)
    - auditing Claude subagent (traps audit 2026-11-02)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2407.08608
---

## What it does

Every streaming kernel has to decide who issues the loads. A warp-specialized design gives the job to dedicated
producer warps (TMA or `cp.async` issue), which hand stages to consumer warps through named barriers or mbarriers.
A consumer-owned design has the warps that do the math also issue their own loads. The choice changes occupancy,
instruction count, register use and how much latency each warp has to hide. the project's projects measured both directions
and both lost where they were tried; the two results together say what determines the answer.

## How it works

**dsx, RTX 5090: splitting a GEMV tile pair between two warps (rejected).** The T16 decode GEMV (`t16d_gemv_K2`)
streams trellis weights with `cp.async` (b9434a0: 34.5 -> 21.0 us, 401 -> 640 GB/s) and decodes each pair of
16-column tiles in one warp. After `cp.async`, throughput scaled with warps per SM (more picks per launch reached
860-1111 GB/s at 12-48 picks), so the next idea was to raise warps per SM without changing the k-split by splitting
each group's 16 tile rows between two warps of a block: each sums its 8 rows into an exact integer partial, the second
hands its partial to the first through shared memory behind a 64-thread named barrier (`bar.sync id, 64`), and the
first adds and does the float step. Prediction: t16d_gemv_3 21 -> about 15.6 us (about 860 GB/s, 49% of peak) and a K1.5/2 layer call 60 -> about 48 us on
the 5090. The doc expected a smaller gain on the RTX 3090 (82 SMs, 21 warps per SM already, about 29 resident at most)
and set the kill rule as below 60% of DRAM peak on the test machine box or no teacher-forced decode gain there.

What happened: the named barriers capped the kernel at one block per SM (ncu
`launch__occupancy_limit_barriers` = 1, and the driver then sized shared memory at 8 KB), giving 145 us per layer call.
With `__syncthreads` instead (idle warps loop along) occupancy rose from 21% to 41%, but the kernel got slower:
t16d_gemv_3 21.0 -> 25.4 us (640 -> 535 GB/s), long-scoreboard stalls 4.3 -> 12.6, warp-instructions per byte
0.69 -> 0.79, layer call 60.3 -> 62.2 us. Halving a warp's rows halved its bytes in flight, so the SM's total bytes in
flight stayed the same while the split added instructions. The output was bit-exact (hash unchanged), so the loss was
pure performance.

**Muse, H200: moving loads onto consumer warps (rejected).** The hj loop tried the opposite on the MoE and dense
paths of the decode layer, removing producer warps and letting consumers issue their own loads:

- Four consumer warpgroups owning the weight TMA: +62.7 us at T128 and +81.1 us at T256, still +55 / +71 us with every
  readiness check deleted, so the cost is not the synchronization.
- Consumer-owned tiny-dense delivery: +33 / +26 us at T1, with instructions 5.6M -> 12.0M.
- Direct activation loads in the T16 reader: 0.63-0.90x.
- Direct activation fragments (LDG into registers) on the MoE board: 10.8-27.5% slower.

The audit's rule: keep a producer warp. Coalesced `cp.async` gathers into shared memory, kept for wide T16 jobs, are
not covered by this trap.

## Why it fits the hardware and the model

The dsx case is a bandwidth problem on a kernel that uses `cp.async`, not TMA. What sets the speed is bytes in flight per SM, and splitting
work across more warps only helps if each warp keeps the same bytes in flight; named barriers also count against a
per-SM barrier limit that can cap occupancy before registers or shared memory do. The Muse case is the reverse on
Hopper: TMA and wgmma are issued by one elected thread, and a producer warp can run ahead across items while consumers
do math. Pushing the loads into consumer warps adds issue work to the critical path of warps that are already
issue-heavy and loses the run-ahead.

The doc's conclusion was that warps per SM alone is not the cap; its next step was per-instruction stall sampling of
the `cp.async` kernel. The T16 kernel that eventually shipped (93979a9) came from shared-activation staging and
loop-invariant offset changes instead: 95.4 -> 54.2 us per six-expert layer call at K1.5/2 on the 5090, and about 1.1%
at model level on the 3090.

## Results

| Experiment | Project | Conditions | Result |
|---|---|---|---|
| Two warps per T16 tile pair, named barriers | dsx | RTX 5090, DeepSeek V4.1 T16 experts, K1.5 gate/up, 64 experts (no L2 reuse), sudo ncu | 1 block/SM (barrier limit), 145 us per layer call |
| Same with `__syncthreads` | dsx | same | occupancy 21 -> 41%, t16d_gemv_3 21.0 -> 25.4 us, layer call 60.3 -> 62.2 us |
| Consumer-owned weight TMA | muse-kernel | H200, decode layer MoE, T128 / T256 | +62.7 / +81.1 us; +55 / +71 us without readiness checks |
| Consumer-owned tiny-dense delivery | muse-kernel | H200, T1 | +33 / +26 us; instructions 5.6M -> 12.0M |
| Direct activation loads (T16 reader) | muse-kernel | H200 | 0.63-0.90x |
| Direct activation fragments | muse-kernel | H200 MoE board | 10.8-27.5% slower |

**Outside data point (Open Kernel Challenge Guild thread 105, Oct 31-Nov 1, reported in the team's Nov 3 sweep notes,
not reproduced).** prateekm1007 posted a producer-share curve for a TMA-ring kernel: as the share of the CTA's threads
spent on the producer fell from 50% to 6.25%, normalized speedup rose 0.453 -> 0.743 -> 0.914, and going from 2 to 4
ring stages added 4.3% at 512 threads. In the same thread nikebp reported that decode designs feeding `mma.sync` from
registers (consumer-owned loads) hit an issue wall of about 900-1,500 cycles per step against a 276-cycle tensor-core
floor. Both fit the rule above: once one thread can issue the bulk copy, every extra producer warp is issue capacity
taken from the consumers.

## Tradeoffs and pitfalls

- Check `launch__occupancy_limit_barriers` when adding named barriers. The per-SM limit on named barriers can drop
  occupancy to one block per SM, and the driver may then shrink the shared-memory carveout.
- More warps per SM is not more bandwidth if each warp's bytes in flight shrink by the same factor. Count bytes in
  flight per SM, not warps (see [littles-law-bytes-in-flight-weight-streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)).
- Deleting readiness checks is a good falsifier: if the cost stays, synchronization was not the problem.
- Neither direction is a universal rule. A dedicated producer wins where one thread can issue bulk copies (TMA) and the
  consumers are issue-bound; consumer-owned loads (or per-warpgroup ownership, see [per-warpgroup-local-stage-sync](<./per-warpgroup-local-stage-sync.md>)) win
  where the shared barrier, not issue, is the cost. FlashMLA's dense decode kernel also has no producer warpgroup: each
  of its two warpgroups issues its own TMA loads.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)

## Related techniques

- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<./warp-specialized-attention-producer.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<./setmaxnreg-producer-consumer-register-split.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<../gemm-gemv/cp-async-weight-staging-bytes-in-flight.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [Per-warpgroup stage sync with named barriers (WG_LOCAL)](<./per-warpgroup-local-stage-sync.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [elect.sync instead of lane-0 guards for TMA / bulk-copy issue](<./elect-sync-single-thread-issue.md>)

<!-- END GENERATED REFERENCES -->
