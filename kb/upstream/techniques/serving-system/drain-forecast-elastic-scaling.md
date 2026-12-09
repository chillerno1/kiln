---
id: drain-forecast-elastic-scaling
name: Elastic scaling from drain forecasts and learned output length/capacity
category: serving-system
secondary_categories:
  - prefill-batching
  - methodology
summary: Before buying another rented GPU host, forecast when the existing ready and pending hosts
  will drain the known token work (using learned p90 output lengths, learned capacity and startup
  quantiles), and launch a candidate only if it is ready before that drain time and improves
  completion by at least minimum_scale_gain_s.
hardware:
  - any (fleet-level controller)
  - RunPod L40S, L4, RTX 4090 in the live gauntlet
hardware_features: []
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: other
related:
  - fleet-simulator-replay-calibration
  - conservative-kv-admission-no-preemption
  - non-blocking-fleet-control-loop
  - cancel-slow-starting-hosts
  - announced-load-prewarm
  - measured-network-cpu-aware-placement
  - idle-tail-from-request-spacing
projects:
  - project: switchyard
    status: default
    date: 2026-10-12
    result: "Late-capacity fixture: extra launches 7 -> 0, burst completion 10.364 s both, modeled fleet
      cost $0.12597 -> $0.02778; cloud-observation replay (13,230 calls): pod launches 18 -> 15,
      capacity rejections 165 -> 114"
  - project: switchyard
    status: default
    date: 2026-10-10
    result: "Mixed workload, 3,000 tok/s burst target: planned-hybrid 4,040 tok/s at $0.7348 (meets) vs
      reactive 7,053 tok/s at $1.7474 (meets) vs cheapest-elastic 2,378 tok/s at $0.5266 (misses)"
lineage:
  origin: Original to Switchyard. the project team set the goals (maximize throughput, minimize cost
    and TTFT) on 2026-10-10 and asked on 2026-10-12 for scheduler changes derived from the RunPod
    fleet experiments; Codex agents designed and implemented the planner. No outside source is cited
    for the drain-forecast rule.
  credit:
    - the project team (direction)
    - Codex agents in the Switchyard thread (implementation)
  confidence: high
  source_urls: []
---

## What it does

Switchyard rents GPU hosts (RunPod pods) on demand to serve bursty work such as 1,000-call eval or judge runs. A
naive elastic policy buys another host whenever the queue is long and a cheap host is advertised. On finite bursts
that wastes money: a new pod takes tens of seconds to allocate, hydrate and load, and by the time it is ready the
existing hot endpoint has already drained the queue. The live gauntlet recorded exactly this. Second pods started,
billed, and got no routing at all.

Contribution-based scaling asks a different question before every purchase: will this host contribute anything
before the hosts we already have finish the known work? The planner forecasts the drain time of existing ready and
pending hosts, and admits a candidate only if its forecast readiness comes before that drain time and it improves
the forecast completion by at least `minimum_scale_gain_s` (default 1.0 s). The forecast inputs are learned from
delivered traffic: p90 output length per workload bucket, effective capacity from drained windows, and p90 startup
time per host profile.

## How it works

**Inputs the scheduler sees.** Every request arrives as a tokenized plan: input tokens are known exactly, output
has a planned estimate plus a hard maximum. Announced jobs (planned-hybrid policy) become visible after
`announced_s`. Pending launches carry reserved capacity and quoted hourly cost but no routable endpoint.

**Drain forecast.** For each model, the planner sums remaining work (input work plus planned output tokens) and
divides by the usable capacity of compatible ready hosts, plus pending hosts from their forecast ready times. While
a call streams, its generated-token count reduces the remaining estimate, with a floor so a call that outlives its
estimate does not disappear from demand.

**Admission rule for a candidate profile.**

```
t_ready  = now + startup_quantile(profile)          # p90 allocation-to-ready
t_drain0 = forecast_drain(existing + pending)
t_drain1 = forecast_drain(existing + pending + candidate)
launch iff t_ready < t_drain0 and (t_drain0 - t_drain1) >= minimum_scale_gain_s
```

A desired-throughput target shortens the preferred planning horizon. If the target cannot be met, a host that
arrives after the target window is still accepted when it improves the drain time. With zero capacity, one
best-effort launch is always allowed even if its startup exceeds the window. Pending launches count as forecast
capacity, so the next decision does not double-buy. `maximum_pending_allocations` (default 2) bounds concurrent
provider calls.

**Learned estimates (adaptive policy, `Scheduler::observe(SchedulerFeedback)`).**

| Estimate | How it is learned | Bounds |
|---|---|---|
| Output length | p90 of completed calls once `minimum_samples` (4) exist, bucketed by model, modality, service class, adapter, log input-length bucket, log output-limit bucket and whether caching was requested | capped at each request's hard max; `history_limit` 128 per bucket; at most 1,024 buckets |
| Effective capacity | completed homogeneous windows that drained a node: input work and delivered output divided by elapsed client time; summed request durations give concurrency; failed or mixed-bucket windows dropped | lower-quartile ratio x `capacity_safety_fraction` 0.9, capped by `maximum_capacity_multiplier` 2.0 |
| Startup | p90 of observed allocation-to-ready | per profile |
| Allocation success | Laplace-smoothed acceptance probability from success/rejection history; slow provider responses add a placement penalty; observed rejections set hard cooldowns | bounded history |

Learning changes beliefs only. KV admission still reserves input tokens plus the hard output limit, so a wrong
output estimate can cost money or latency but never overcommit memory.

**Policy family.** Five reference policies share the contribution rule: warm-only (fixed preallocated fleet),
reactive (scale after arrived demand plus a delay), cheapest-elastic (rental price per predicted capacity),
planned-hybrid (announced work, startup quantiles, service-class priority with aging, reserved warm slots for short
requests, weighted fluid service shares) and adaptive (planned-hybrid plus host probes, slow-start cancellation and
the learned estimates above).

## Why it fits the hardware and the model

The rule pays off when host startup (allocation, image pull, weight hydration, load) is long compared with the
work it would serve, which is the normal case for rented pods: tens of seconds to minutes against bursts that a
warm endpoint finishes in seconds. It matters less for long steady traffic, where any host that starts eventually
gets work, and it depends on calibrated startup and capacity numbers; on a fleet with no history it falls back to
priors.

## Results

All numbers are from Switchyard's simulator or analytical fixtures, not new cloud runs.

| Scenario | Baseline | With contribution scaling / learning |
|---|---|---|
| Late-capacity fixture: 1 hot node, 32-call burst, 45 s startup, unattainable target | 7 extra launches, $0.12597 modeled fleet cost | 0 extra launches, $0.02778; burst completion 10.364 s and p95 TTFT 7.884 s in both |
| Cloud-observation replay, 33 workloads x 3 seeds, 13,230 calls (commit [revision omitted]) | 18 pod launches, 165 capacity rejections | 15 launches, 114 rejections, 0 invalid decisions |
| Held-out accuracy gate (>20% throughput or p95 TTFT error) | 30 / 72 replays fail | 30 / 72, unchanged |
| Adaptive policy whole-simulator time, 1,000 requests | 23.043 ms | 34.738 ms (about 51% more bookkeeping); other policies +13-16% |

Policy comparison (docs/RESULTS.md, medians over seeds 7, 8, 9; mixed workload of 1,200 burst + 180 short + 300
dependent calls, burst target 3,000 output tok/s within 180 s):

| Policy | Burst tok/s | Client TTFT p95 | Rental USD | Target met |
|---|---:|---:|---:|---|
| Warm only | 662 | 567.84 s | 0.2950 | No |
| Cheapest elastic | 2,378 | 156.76 s | 0.5266 | No |
| Planned hybrid | 4,040 | 87.68 s | 0.7348 | Yes |
| Adaptive | 4,040 | 87.68 s | 0.7348 | Yes |
| Reactive | 7,053 | 50.40 s | 1.7474 | Yes |

Planned hybrid spends about 58% less than reactive while meeting the burst objective; reactive buys lower TTFT. On a
1,000-call burst targeting 2,000 tok/s, planned hybrid reached about 3,117 tok/s at $0.4091 while cheapest elastic
reached about 1,896 tok/s at $0.4400 and missed.

## Tradeoffs and pitfalls

- A wrong startup prior can skip a host that would have helped, or admit one that arrives too late. The whole rule is
  only as good as the startup and capacity calibration.
- Low advertised hourly cost does not mean a purchase helps a finite workload: startup, memory-fitting batches and
  idle billing can make the cheaper host the more expensive choice (cheapest-elastic lost on both cost and target).
- The live gauntlet failure that motivated this (second pods billed with no routing) is the canonical case to test
  against; Switchyard keeps a late-capacity regression for it.
- Reactive still wins on TTFT at about 2.4x rent; no single policy is best for every objective.
- Repeated seeds check reproducibility, not independent cloud samples, and the service model still misrepresents
  mixed-length workloads, so replay gains are directional.
- Learning adds measurable controller overhead (+51% simulator time for adaptive at 1,000 requests).
- Custom scheduler wrappers around `BuiltinScheduler` must forward `observe` as well as `decide`, or learning is
  silently off.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Deterministic GPU-fleet simulator calibrated by cloud replay](<./fleet-simulator-replay-calibration.md>)
- [Conservative KV admission: reserve prompt plus max output, no preemption](<../prefill-batching/conservative-kv-admission-no-preemption.md>)
- [Keep provisioning and host-state reads off the routing loop (background tasks with pending-capacity intents)](<./non-blocking-fleet-control-loop.md>)
- [Cancel slow-starting hosts from measured hydration bandwidth and image-pull timeouts](<./cancel-slow-starting-hosts.md>)
- [Pre-warm capacity from expected-load announcements and queue growth](<./announced-load-prewarm.md>)
- [Host placement by measured object-store throughput and single-thread CPU speed](<./measured-network-cpu-aware-placement.md>)
- [Short serving idle tail lengthened by observed request spacing](<./idle-tail-from-request-spacing.md>)

<!-- END GENERATED REFERENCES -->
