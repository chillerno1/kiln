---
id: idle-tail-from-request-spacing
name: Short serving idle tail lengthened by observed request spacing
category: serving-system
secondary_categories: []
summary: Keep a serving node (Modal container or RunPod pod lease) up for a 20 s idle tail after its
  last request, lengthened to 1.5x the median of its recent request gaps within 20-90 s, so sparse
  traffic stops paying for long idle windows while steady trickles keep their warm container.
hardware:
  - Modal L4/A10/L40S/H100 containers
  - RunPod pods
hardware_features:
  - Modal GPU memory snapshot restore (~3 s billed)
  - Modal autoscaler scaledown_window
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - Qwen3.8-27B
  - other Bullet Train library models
bottleneck: other
related:
  - gpu-memory-snapshot-restore
  - announced-load-prewarm
  - drain-forecast-elastic-scaling
  - cross-provider-bridge-serving
  - least-loaded-pool-routing-adapter-affinity
  - fleet-simulator-replay-calibration
projects:
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: "Exact 24 h same-traffic replay after go-live: 13,914 -> 10,183 Modal billed seconds
      (-26.8%), cold starts 99 -> 108, about $1.52/day saved at Oct 8 volume"
lineage:
  origin: Original to Bullet Train. The cost analysis in docs/costs-2026-10.md modelled fixed 20 s and
    15 s tails and a count-based adaptive window, and concluded that a rule keyed on recent request
    spacing would do better; the project team set the 20 s floor plus spacing rule on 2026-10-08.
  credit:
    - the project team (policy decision)
    - Claude Code sessions for Bullet Train (analysis, implementation, replay reports)
    - Modal (snapshot restore and autoscaler API)
  confidence: high
  source_urls: []
---

## What it does

A scale-to-zero serving node has to decide how long to stay up after its last request. Bullet Train's Modal apps used
a fixed 60 s window. A cost replay of real traffic in October 2026 showed that this idle tail, not inference and not
cold starts, was most of the bill. GPU utilization (seconds with a request in flight over billed seconds) was 17-22%,
and one idle tail cost 5-30 times as much as a GPU-snapshot restore, which Modal bills at about 3 s.

The fix is a short default tail of 20 s that stretches when a node's traffic shows a rhythm. The tail becomes 1.5x the
median of the node's recent request gaps, clamped to 20-90 s. A lone request gets 20 s. A client calling every 40 s
gets a 60 s tail and keeps its container between calls.

## How it works

The rule itself, from `bullet/serve/__init__.py`:

```python
def spacing_tail(starts, floor=20.0, cap=90.0, k=1.5, recent=5):
    starts = sorted(starts)[-(recent + 1):]      # last 6 request start times
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    if len(gaps) < 2:                             # fewer than three requests
        return floor
    gaps.sort()
    return min(cap, max(floor, k * gaps[len(gaps) // 2]))
```

Wiring:

- `_recent_requests` reads request start times per node from the `usage` table over the last 600 s.
- For each live serve node the keeper computes the tail, then `want = max(last_request_at + tail, holds' until)`
  per endpoint. An endpoint's own `idle_s` option wins over the computed tail, and holds (expected-load announcements,
  admin warms) still extend the node up to their own limits.
- Pods: the tail feeds the pod lease directly.
- Modal: `Modal.set_tail` calls `modal.Server.from_name(app, "VLLM").update_autoscaler(scaledown_window=...)` on the
  app, but only when the target moves by 5 s or more, and at most every 30 s. A redeploy resets the window to the
  app's configured `scaledown_s`, which is the floor.
- `serve.idle_s` and `providers.modal.scaledown_s` default to 20. `bullet report costs` replays the same rule, so the
  saving can be measured on past traffic.

## Why it fits the hardware and the model

The rule pays off because a restore is cheap. Modal's GPU memory snapshots restore a warmed vLLM in about 3 s of billed
time (roughly $0.001), so an extra cold start costs far less than 40 s of idle GPU. Small models (0.8B-4B) on L4/A10
or L40S containers see sparse, bursty traffic from dogfood sessions and evals. Most gaps are either short (a session's
consecutive calls) or long (minutes), so a short floor catches the long gaps and the spacing rule covers the short,
regular ones. Without cheap restores, as with RunPod pods that take tens of seconds to start, the same rule still
applies to the lease. A longer floor would make sense there, because each extra start costs more.

## Results

Modelled on real traffic before the change (`docs/costs-2026-10.md`, billed container-seconds, one container per
base):

| Model | 60 s tail (old) | 20 s tail | 15 s tail | Adaptive by count (15 s lone, 60 s steady) |
|---|---|---|---|---|
| qwen3.5-0.8b | 3,623 s, 29 starts | 2,266 s (-37%), 41 starts | 2,063 s (-43%), 46 starts | 3,356 s (-7%), 32 starts |
| qwen3.5-2b | 721 s, 6 starts | 465 s (-36%), 10 starts | 418 s (-42%), 11 starts | 631 s (-12%), 6 starts |

The count-based adaptive window kept most tails, which is why the shipped rule keys on spacing instead.

Measured after go-live (prod, about 9:33 pm PT on 2026-10-07; same-traffic replays of old rule against new):

| Window | Billed seconds | Starts | Notes |
|---|---|---|---|
| First 9.5 h, thin traffic | 2B -33%, 0.8B -32% | no measurable increase | about $0.55-0.60/day |
| Full day | 19-38% fewer per model | 0.8b +7, 2b +4, 4b +2, 27b +2 | utilization 2-3x higher |
| Exact 24 h (Oct 7 9:33 pm to Oct 8 9:33 pm PT) | 13,914 -> 10,183 s (-26.8%) | 99 -> 108 | about $1.52/day; 14.6k real requests (7.8k Modal, 6.8k pods) |

## Tradeoffs and pitfalls

- More cold starts (99 to 108 a day). Each one adds latency for that request: a restore is 10-20 s end to end, mostly
  Modal's queue, even though it bills about 3 s.
- Cold-wait medians rose to 22-46 s in the full-day rerun. The report attributed that to Modal queueing and snapshot
  rebuilds, not to the tail rule, so read cold-start metrics with snapshot builds classified (rebake, first build on a
  new GPU type, or unexplained).
- Rate-limit the autoscaler updates. Calling `update_autoscaler` on every keeper tick would thrash the app; the 5 s
  step and 30 s interval prevent that.
- A redeploy silently resets the Modal window to the floor until the next update. That is safe in direction (shorter)
  but means the first minutes after a deploy run at 20 s.
- Exclude test traffic (`labels.test`) from replays, or the rule is evaluated on synthetic gaps.
- Scheduled report jobs created in a session never fired once the session ended; the full-day replay was rerun by
  hand. Chase scheduled reports.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Pre-warm capacity from expected-load announcements and queue growth](<./announced-load-prewarm.md>)
- [Elastic scaling from drain forecasts and learned output length/capacity](<./drain-forecast-elastic-scaling.md>)
- [Bridge serving: fast-start provider answers first, sustained traffic moves to a cheaper node](<./cross-provider-bridge-serving.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Deterministic GPU-fleet simulator calibrated by cloud replay](<./fleet-simulator-replay-calibration.md>)

<!-- END GENERATED REFERENCES -->
