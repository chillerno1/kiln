---
id: relaxed-poll-single-acquire
name: Relaxed counter retries with one acquire on success
category: low-level-gpu
secondary_categories:
  - moe
  - attention-kernels
summary: Spin on a completion counter with relaxed loads and issue a single acquire fence only after
  the poll succeeds, so each retry stops paying an acquire (CCTL.IVALL cache invalidate); it
  qualified once on the Muse MoE board and was subfloor when transferred to the decode layer.
hardware:
  - H200 (sm_90a)
hardware_features:
  - ld.relaxed.gpu
  - fence.acq_rel.gpu
  - CCTL.IVALL
  - griddepcontrol
model_features:
  - NVFP4 routed experts with per-expert completion counters
  - split attention with cooperative completion counters
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge model)
bottleneck: latency/launch
related:
  - software-grid-barrier-parity-counters
  - graph-replay-safe-flags-and-dependency-counters
  - release-atomic-instead-of-threadfence
  - gemm1-gemm2-readiness-signaling
  - mbarrier-trywait-timehint-profiling
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: MoE board full6 primary median 1.00351956, fresh 1.00320808 (64 routes, four pads, 3x20),
      both above the .30% floor; 40 distribution gates and 120 changing/wrap gates pass
  - project: muse-kernel
    status: experimental
    date: 2026-11-03
    result: "decode-layer transfers subfloor: router+poll+fixup 1.002424, reader expert completion
      1.002652 (CCTL 2 -> 1), attention counters 1.002734; M1/M8 down-ready 1.0003/.9992; rw
      attention transfer d1full 1.007907 and final stack4 1.003011/1.003204, Quick 1.0082"
lineage:
  origin: original to the project's Muse hj lanes (bytes MoE-board lane, then trunk, d16moe and rw
    decode-layer lanes)
  credit:
    - the project's Muse hj Codex lanes (bytes, trunk, d16moe, rw)
  confidence: high
  source_urls: []
---

## What it does

Kernels that wait for another CTA's result poll a global counter until it reaches a target. Written the obvious way,
each poll is an acquire load, and on Hopper an acquire at GPU scope emits a cache invalidate (CCTL.IVALL) every time
it runs. This technique polls with relaxed loads and issues one acquire fence only after the counter has reached its
target, which keeps the ordering guarantee for the data read afterwards and drops the invalidate from every failed
retry.

## How it works

The release side is unchanged: producers publish with a release store or a release atomic. The consumer loop reads the
counter with `ld.relaxed.gpu`, sleeps or retries while it is short, and after the first successful read executes one
`fence.acq_rel.gpu` (or an acquire load of the same word) before touching the published data. The native SASS check
is that the polling loop's CCTL count falls (the trunk reader port went from 2 to 1 CCTL per loop) without new spills.
The bytes lane kept the release counters, coherent loads, rendezvous and nanosleep naps exactly as they were.

## Why it fits the hardware and the model

It helps only where the consumer actually spins many times. On the MoE board the small-token readers wait on per-expert
completion often enough that the invalidates showed up. On the decode layer most waits are bounded by the producer:
an M1 profile found the down-ready loop's CCTL.IVALL stalls at 75 samples out of 20,739 executed, so removing them
could not move the layer.

## Results

On the Muse MoE board (bytes lane, Nov 2, 2026), the poll_bundle with relaxed retries and one acquire on success was
selected at full6 primary 1.00351956 and fresh 1.00320808, both above the .30% keep floor, with all distribution and
changing-input gates passing and no active spills (145/149/96 registers).

Transfers to the decode layer were all below the floor. trunk's router + poll + ordered WGS fixup port measured
1.002424; one successful acquire for resident-reader expert completion 1.002652 (reader16/32 native 2384/3808
instructions unchanged, CCTL 2 -> 1); relaxed retries in attention completion-counter waits 1.002734. d16moe's readable
poll + fixup composition was 1.002999 against a 1.003 floor. On the MoE-board readers at M16/M32 the port was flat
(1.00004/.99971), and on M1/M8 down-ready retries it was 1.00026/.99919 because producer readiness bounds the wait.
rw's transfer of successful-only acquires to the attention loops was the one positive leaf (d1 full 1.007907, the other
shapes 0.99998-1.0047) and went into a final stack that measured 1.003011/1.003204 with Quick 1.0082.

## Tradeoffs and pitfalls

- The fence after success is required: dropping it leaves the published data unordered behind the counter read.
- Measure how often the loop actually retries before expecting a gain; if the producer is late, the waiting time is
  the producer's, not the poll's.
- A gain on one board did not transfer to the composed layer, where the same counters sit behind other waits.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Software grid barriers: parity-alternating counters and spin-wait polling](<./software-grid-barrier-parity-counters.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<./release-atomic-instead-of-threadfence.md>)
- [Fine-grained GEMM1 -> GEMM2 readiness signaling inside one MoE launch](<../moe/gemm1-gemm2-readiness-signaling.md>)
- [mbarrier try_wait timeHint as a profiling aid](<./mbarrier-trywait-timehint-profiling.md>)

<!-- END GENERATED REFERENCES -->
