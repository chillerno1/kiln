---
id: cta-contiguous-weight-ranges
name: Per-CTA distant contiguous weight ranges beat all CTAs sweeping one window
category: low-level-gpu
secondary_categories:
  - moe
  - gemm-gemv
summary: When 132 CTAs stream weights from HBM, give each CTA its own contiguous slice far from the
  others; a round-robin unit order in which all CTAs sweep one moving ~4.7 MB window together
  streamed about 18% slower on H200 with the same bytes and ring, so work distribution must be
  judged by each CTA's address range over time, and load imbalance fixed with static cost tables
  rather than interleaving.
hardware:
  - H200 (sm_90a, 132 SMs, HBM3e)
hardware_features:
  - HBM channel and bank locality
  - DRAM page policy
  - TMA bulk weight ring
model_features:
  - MoE expert weights concatenated and split across CTAs
  - routing-dependent per-expert work
models:
  - Muse Spark challenge model (decode_layer fused MoE)
bottleneck: memory bandwidth
related:
  - atomics-off-lockstep-path
  - littles-law-bytes-in-flight-weight-streaming
  - cp-async-weight-staging-bytes-in-flight
  - stream-k-and-tile-stealing
  - in-kernel-globaltimer-phase-stamps
  - physical-address-sorted-kv-reads
  - activation-before-weight-flood
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-29
    result: "Round robin vs contiguous: gate/up end at v1 (144 MB) 38.1 -> 45.1 us; end-to-end d1 / v1 /
      d16 21.98 / 62.05 / 64.67 -> 25.36 / 74.61 / 78.99 us; without integer divides still 25.34 /
      74.16 / 77.39 vs 21.42 / 61.41 / 64.26"
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: Kept as the MoE split; refits of the cost tables to phase-local durations lost 3-5 us in the
      timed layer, so tables are tuned on end-to-end time
lineage:
  origin: "Original to the project's Muse team: measured by the Muse Supervisor's decode-wf okctl
    probes on 2026-10-29 with per-CTA %globaltimer stamps."
  credit:
    - the project's Muse team (Muse Supervisor, decode-wf okctl)
  confidence: high
  source_urls: []
---

## What it does

A weight-streaming kernel with G CTAs has a choice of how to hand out units (here 36 KB weight units). Contiguous:
CTA c streams units [c * N/G, (c+1) * N/G), its own ~1.1 MB slice. Round robin: CTA c's k-th unit is unit k * G + c,
so at any moment all CTAs read neighboring units inside one ~4.7 MB window that slides through the matrix. Both read
the same bytes with the same ring depth. On H200 the round-robin order was about 18% slower in the streaming phase.

The rule the Muse team wrote down: how the CTAs collectively walk memory sets bandwidth, not just bytes in flight.
Any change of unit order, work distribution or pooling must state each CTA's address range over time.

## How it works

Keep the default split contiguous over the concatenated experts, and fix load imbalance statically. The team's fused
MoE gives each CTA a range chosen from cost tables (per unit type, per routing pattern) that are fit on end-to-end
timed runs. Interleaving is not used to balance work.

Why round robin was attractive: with contiguous ranges over concatenated experts, no expert's gate/up result is
complete until nearly every CTA has finished, so the down projection waits for the slowest CTA plus a readiness
credit (about 1.1-1.6 us). Round robin with a credit per expert would let down start on early experts. The no-wait
probe (down skipping its readiness wait, wrong output) bounded that gain at -1.5 us.

What happened instead: gate/up itself got slower (v1: 38.1 -> 45.1 us), which more than erased the bubble. A build of
round robin without integer divides (so the index math was not the cause) was just as slow, and the team attributed
the loss to the access pattern. The first notes also listed a second candidate, 8 x-register reloads per CTA at the
expert switches; the no-divide build did not remove those, so that explanation was argued away rather than measured
away.

The team's interpretation is that 132 CTAs working inside one small window concentrate requests on fewer HBM
channels/banks and pages at a time, while distant ranges spread them; the notes record the measurement and the rule,
not a channel-level proof.

## Why it fits the hardware and the model

H200 decode MoE kernels are HBM-bound: gate/up streams at 3.6-4.1 TB/s and down at 3.9 TB/s once it starts. At that
level a few percent of lost DRAM efficiency is microseconds. The Muse MoE's per-expert work depends on routing, so
balancing is a real problem, but per-CTA lateness turned out to be systematic (same CTAs late run after run,
correlation 0.92-0.99 between even and odd runs; at large T it follows the work range, +0.74..+0.98 correlation by
range when ranges were rotated by 66 CTAs). Systematic lateness is what a better static table fixes.

## Results

| variant | conditions | d1 / v1 / d16 end (us) |
|---|---|---|
| contiguous (base) | H200, fused MoE, eager, cold L2, no PDL, judge routing | 21.98 / 62.05 / 64.67 |
| round robin + per-expert credit (OKC_RR) | same | 25.36 / 74.61 / 78.99 |
| round robin without integer divides | same, base re-run 21.42 / 61.41 / 64.26 | 25.34 / 74.16 / 77.39 |
| no-wait probe (bound on the bubble) | same | -1.5 us |

Gate/up end at v1 (144 MB of weights): 38.1 us contiguous vs 45.1 us round robin, about 18% slower. The ledger records
the end-to-end deltas as +3.4 / +12.6 / +14.3 us.

Later, invariant 16 added a second rule about the tables themselves: two refits of the large-T phase-A cost tables to
per-CTA phase-A durations lost 3-5 us in the timed layer even though the fits transferred across routings. Judge a
split on the unstamped build's end-to-end time.

## Tradeoffs and pitfalls

- Static tables must be refit when the routing distribution, unit size or kernel changes.
- Stamped (instrumented) builds can show no change where the unstamped build loses; fit and judge on unstamped
  end-to-end time.
- Dynamic tails (work stealing) are the other way to fix imbalance, but they must keep each CTA on its own range and
  keep the claim atomic off the lockstep producer; the one attempt that did neither also lost (see
  [atomics-off-lockstep-path](<./atomics-off-lockstep-path.md>)).
- Pooling schemes (many CTAs reading a shared pool of small units) quietly turn into the round-robin pattern; draw the
  address-over-time picture before building one.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Keep global atomics and work claims off the lockstep warp](<./atomics-off-lockstep-path.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<../gemm-gemv/cp-async-weight-staging-bytes-in-flight.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<../methodology/in-kernel-globaltimer-phase-stamps.md>)
- [Physical-address-sorted KV reads and page sorting (rejected)](<../kv-cache/physical-address-sorted-kv-reads.md>)
- [Issue the activation load before the weight ring flood](<./activation-before-weight-flood.md>)

<!-- END GENERATED REFERENCES -->
