---
id: non-blocking-fleet-control-loop
name: Keep provisioning and host-state reads off the routing loop (background tasks with
  pending-capacity intents)
category: serving-system
secondary_categories:
  - prefill-batching
  - methodology
summary: Run cloud provider create calls and passive per-node /state reads as owned background
  tasks, with launch intents that reserve an instance slot and its quoted cost, so the single
  routing loop keeps refilling freed request slots instead of serially awaiting seconds-long HTTP
  calls.
hardware:
  - RunPod L4 and RTX 4090 pods
  - any cloud fleet
hardware_features: []
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: latency/launch
related:
  - drain-forecast-elastic-scaling
  - fleet-simulator-replay-calibration
  - cancel-slow-starting-hosts
  - announced-load-prewarm
  - measured-network-cpu-aware-placement
  - least-loaded-pool-routing-adapter-affinity
  - remove-scheduler-host-collectives
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "Old serial path spent 43.8 s of a 190.6 s burst (0.8B), 144.0 of 278.3 s (2B) and 162.2 of
      298.8 s (4B) awaiting /state on L4; 4B finished 341 of 1,000 calls. After: RTX 4090 4B
      finished 1,470 of 1,470 calls, burst 199.9 s (not a controlled A/B)"
  - project: switchyard
    status: default
    date: 2026-10-12
    result: "Live HTTP contract tests: provider creation can be delayed while hot requests keep being
      served, with correct reservation and cleanup accounting; the scheduler update it shipped in
      cut replayed pod launches 18 -> 15 and capacity rejections 165 -> 114 on 13,230 calls"
lineage:
  origin: "Original to switchyard: derived by Codex agents from summing state-fetch durations in live
    gauntlet journals, under the project's direction to implement scheduler heuristics from the
    fleet experiments."
  credit:
    - the project team (direction)
    - Codex agents in the Switchyard thread (diagnosis and implementation)
  confidence: high
  source_urls: []
---

## What it does

Switchyard's live runtime has one controller loop that drains request completions, observes hosts, decides, and
dispatches. Two kinds of slow I/O lived inside that loop. First, passive `/state` reads of each node's agent
(hydration progress, readiness) were awaited one after another before every decision. Second, provider calls to
create a pod could take seconds. While the loop waited, inference completions piled up unconsumed, so freed
request slots stayed empty and bursts ran far below the hardware's rate.

The fix moves both off the loop. State reads become independently owned tasks, one outstanding per node, whose results
the loop picks up between dispatch iterations. A provisioning decision records a launch intent and hands cache lookup,
ticket publication and provider creation to a bounded background task.

## How it works

Passive observations (commit [revision omitted]):

- A task-ID map tracks at most one outstanding `/state` read per live node, keyed to a stable node index.
- Each loop iteration drains finished tasks. A completed or failed task is removed from the map before its result is
  applied. Results for nodes that have since terminated are discarded.
- During startup an observation failure still counts against the node's startup deadline. After a node is ready, a
  transient failure keeps its last observed state instead of marking it down.
- Cleanup cancels and joins every pending read before releasing owned GPU resources.
- Explicit scheduler `ProbeHost` operations keep their bounded synchronous path. Only passive reads moved.

Background provisioning (commit [revision omitted]):

1. On a provision decision, write a launch intent. It reserves one instance slot and the quoted $/h against the run
   budget, and the controller also counts its elapsed estimated cost.
2. Spawn a background task for cache lookup, ticket publication and the provider create call.
   `maximum_pending_allocations` (default 2) bounds concurrent cloud I/O.
3. A pending intent contributes forecast capacity to scaling decisions but has no routable endpoint ID, so requests
   keep flowing only to observed ready hosts.
4. Later iterations collect completions. An accepted pod is journaled in the ownership journal before endpoint setup,
   and its actual quote is re-checked against the fleet budget including other reservations. A definite rejection
   releases the reservation, records the outcome and starts a provisioning cooldown. An ambiguous result (timeout,
   unknown status) stays in the ownership journal for reconciliation.
5. Cleanup drains outstanding provider operations instead of aborting them, because an aborted create may still have
   produced a billed pod, then reconciles and terminates everything owned.

The fleet simulator models the same thing: delayed rejections appear as pending capacity until their completion event.

## Why it fits the hardware and the model

Small models on cheap GPUs finish requests quickly. A 0.8B request completes in well under a second, so a routing
loop that stalls for hundreds of milliseconds per state read wastes a large share of the GPU's capacity. Rented hosts
also have slow, variable control planes: agent `/state` over a provider proxy, provider create APIs that take seconds
and sometimes fail for capacity. The faster the engine, the more a serial control loop dominates. The same rule
applies to any single-threaded router or scheduler: never await remote I/O on the dispatch path.

## Results

Baseline, raw-range L4 gauntlet (eleven-case corpus, 1,470 requested calls per model), old serial router. Summing the
recorded request/response intervals of state reads during each burst:

| Model | Burst decision span | State reads | Time awaiting state reads | Completed burst calls |
|---|---:|---:|---:|---:|
| 0.8B | 190.609 s | 141 | 43.824 s | 1,000 |
| 2B | 278.282 s | 237 | 143.971 s | 1,000 |
| 4B | 298.836 s | 179 | 162.168 s | 341 (300 s budget expired, 659 unfinished, none failed) |

After the change, RTX 4090 rerun: all 1,470 calls completed across the eleven workloads, and the 1,000-call burst
finished in 199.868 s at 160.106 output tok/s (target 1,000 tok/s). This is a functional cloud gate, not a speedup
measurement. The L4 rerun got no pod, and the expansion host's model hydration took 14.574 s instead of 163.202 s,
which by itself changes the burst's available capacity.

Background provisioning shipped in one scheduler update (commit [revision omitted]) with contribution-based scaling, measured
deployment profiles, adaptive output and capacity estimates, and availability-aware placement. An offline replay of
recorded cloud workloads (33 cases x 3 seeds, 13,230 completed calls either way; `docs/scheduler-feedback-validation.md`)
measured the update as a whole: pod launches 18 to 15, capacity rejections 165 to 114, 0 invalid decisions. The
held-out accuracy gate did not move (30 of 72 replays still exceed 20% throughput or p95 TTFT error). The launch and
rejection gains belong to the bundle; the doc does not split them among its parts.

Contract test `slow_passive_observation_does_not_block_hot_dispatch_or_cleanup`: after a warm completion, the mock
node's `/state` takes 3 s, yet 32 inference calls must complete within 1.5 s while exactly one read is outstanding,
and cleanup must cancel that read without waiting and terminate only the owned mock pod. The live HTTP contract suite
(19 tests: uncertain allocation, rejected scaling, failed hosts, export failures, ownership-safe cleanup) passes.

## Tradeoffs and pitfalls

- Stale state. A node's view can be one read old. The rules for when to keep or discard results (terminated nodes,
  transient failures after ready, startup deadlines) are what make that safe.
- Never abort a provider create in cleanup. It may have produced a paid instance. Drain it, journal it, and terminate
  it.
- Reserve cost at intent time. Otherwise several in-flight creates can each pass the budget check and together
  exceed it.
- The diagnosis method matters. Summing awaited state-read intervals per burst exposed the bottleneck, where decode
  timing would not have. A later serial FLA comparison showed dispatch gaps up to 359.853 ms, with an observation
  starting 188.493 ms before its predecessor completed, around a 19.6% serial throughput decline. HTTP finish times
  were not recorded there, so the docs leave blocking observation and 100 ms polling as a candidate mechanism, not a
  proven cause.
- Moving reads off the loop does not remove everything. The doc notes provider allocations and explicit host probes
  could still block the controller until [revision omitted] moved provisioning too. The 100 ms poll interval remained.
- Results recorded on different GPUs and hydration conditions are not an A/B. The docs say so for the 4090 rerun.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Elastic scaling from drain forecasts and learned output length/capacity](<./drain-forecast-elastic-scaling.md>)
- [Deterministic GPU-fleet simulator calibrated by cloud replay](<./fleet-simulator-replay-calibration.md>)
- [Cancel slow-starting hosts from measured hydration bandwidth and image-pull timeouts](<./cancel-slow-starting-hosts.md>)
- [Pre-warm capacity from expected-load announcements and queue growth](<./announced-load-prewarm.md>)
- [Host placement by measured object-store throughput and single-thread CPU speed](<./measured-network-cpu-aware-placement.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Take blocking per-step gloo collectives off the scheduler host loop](<./remove-scheduler-host-collectives.md>)

<!-- END GENERATED REFERENCES -->
