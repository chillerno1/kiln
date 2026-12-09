---
id: announced-load-prewarm
name: Pre-warm capacity from expected-load announcements and queue growth
category: serving-system
secondary_categories:
  - prefill-batching
summary: "Start serving containers before they are needed, from three signals: observed load on a
  base model (warm-ahead raises Modal min_containers once load reaches 0.6 of current capacity), a
  client's announcement of a coming batch (POST /v1/endpoints/{id}/expect), and an operator pin
  (POST /v1/admin/warm), so a burst finds capacity already restoring instead of paying a full cold
  start after the queue forms."
hardware:
  - Modal GPUs
  - RunPod pods
hardware_features: []
model_features: []
models:
  - Qwen3.5-4B (measured in 449f5b1)
  - Pocket Model small Qwen bases
bottleneck: latency/launch
related:
  - cross-provider-bridge-serving
  - idle-tail-from-request-spacing
  - gpu-memory-snapshot-restore
  - least-loaded-pool-routing-adapter-affinity
  - drain-forecast-elastic-scaling
projects:
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: unmeasured
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: unmeasured
  - project: other:bullettrain
    status: default
    date: 2026-10-12
    result: fixed the case where a 64-call expect started one container (spread over within_s); before
      the cap, 64-call bursts ran 23-27 s a call and up to ~4 min
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: unmeasured
lineage:
  origin: Original to Bullet Train serving (Claude Code sessions for the project team); asked for by
    the Pocket Model Main Dev session as 'expected load, admin warm, warm-ahead'. No outside source.
  credit:
    - the project team
    - Pocket Model Main Dev session
    - Claude Code (Bullet Train sessions)
  confidence: high
  source_urls: []
---

## What it does

Bullet Train serves Pocket Model's small models on Modal (fast GPU-snapshot restores) and RunPod pods. Reactive
scale-out only starts a container after a queue has formed, so the first requests of a burst wait for a full restore
or start. Three mechanisms start capacity earlier, each from a different signal:

- **Warm-ahead** reads load the router already sees and adds a container before the existing ones fill.
- **Expected load** lets a client that knows a batch is coming (an eval over N rows) announce it.
- **Admin warm** lets an operator pin warm nodes for a window (a demo, a scheduled eval).

## How it works

**Warm-ahead ([revision omitted]).** The router counts requests in flight per endpoint and the API publishes the counts every
2 s. The keeper takes the larger of the in-flight peak and (arrival rate x measured seconds per call). Once that
reaches 0.6 of what the current containers take at once (8 each), it raises the Modal app's `min_containers` by what
the load needs, at most 4 more, keeps that for 60 s after the load last needed it, and then steps it down. The idle
tail is unchanged. Each decision is a node event `warm_ahead {queue, in_flight, nodes, to, rate_per_s, s_per_call,
text}` and `warm_ahead_end`, hidden from public views.

**Expected load ([revision omitted], then [revision omitted]).** `POST /v1/endpoints/{id}/expect {requests, within_s}` converts the
announcement into a node count. The first version used `ceil(requests x measured s/call / (within_s x 8 at once))`,
clamped to 1-4 containers, held as an "expect" hold until the predicted start plus `within_s`, then expiring on its
own. Modal keeps that many containers through a provider hook (`set_capacity`, applied by the keeper); a pod endpoint
is one node. The 2026-10-12 revision starts `ceil(requests / concurrency)` containers at once (capped at the model's
`max_containers`, else `expect.max_nodes`, now 16) and holds them for `within_s`. `GET /v1/models` now reports
`capacity {per_container, max_containers, max_in_flight}` so clients can size announcements.

**Admin warm ([revision omitted]).** `POST /v1/admin/warm {model, adapter?, minutes, count?}` keeps `count` nodes of a base up,
up to 120 minutes and 8 nodes, with no `hold_max_s` rule. On Modal it sets the app to `count` containers; on pods it
brings up `count` nodes of the pool, one per keeper tick. With an adapter, each node loads it once on start.
`GET /v1/admin/warms` lists holds and `DELETE /v1/admin/warm/{id}` drops one; a released Modal app goes back to one
container.

## Why it fits the hardware and the model

Most Pocket Model traffic goes to small models, where a request takes seconds and a cold start takes much longer. A
Modal snapshot restore is quick (Bullet Train recorded 21-49 s for a 27B), but a restore that lands after the queue
has formed still delays every queued request. Warming is cheap relative to that because Modal bills per active
container-second and the hold expires on its own.

## Results

No aggregate latency measurement was recorded for warm-ahead, expect or admin warm. The one measured problem was the
reason for [revision omitted]: on 2026-10-11 (dogfood v17) a Modal app had no cap in the router, so Modal put up to 78 requests on
a container that serves 8 at speed while it started more (13-27 s each). `qwen3.5-4b` streamed at 131 tok/s with 1-4 in
flight and 17 tok/s with 9-16, and 64-call bursts ran 23-27 s a call and up to about 4 minutes. The first expect
version spread its containers over `within_s`, which started one container for 64 calls.

## Tradeoffs and pitfalls

- Spreading announced capacity over the window defeats the point: an expected burst must start all its containers at
  once ([revision omitted]).
- Pre-warmed capacity is wasted unless the router also caps each container at its real concurrency; otherwise the
  provider piles requests onto the first container and per-stream speed collapses (131 -> 17 tok/s above).
- Holds need an expiry (expect: predicted start + `within_s`; admin: at most 120 min) so a forgotten announcement does
  not keep paid GPUs up. the project's fleet rule is that paid compute holds only on real demand, never on timers alone.
- Warm-ahead decision events are hidden from public views; they are for operators.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Bridge serving: fast-start provider answers first, sustained traffic moves to a cheaper node](<./cross-provider-bridge-serving.md>)
- [Short serving idle tail lengthened by observed request spacing](<./idle-tail-from-request-spacing.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Elastic scaling from drain forecasts and learned output length/capacity](<./drain-forecast-elastic-scaling.md>)

<!-- END GENERATED REFERENCES -->
