---
id: cancel-slow-starting-hosts
name: Cancel slow-starting hosts from measured hydration bandwidth and image-pull timeouts
category: serving-system
secondary_categories:
  - offload-memory
  - methodology
summary: Rented hosts hide their network speed and cache state until they start downloading, so
  measure each starting host's real transfer rate over qualified counter windows, learn per-profile
  bandwidth with an EWMA, and release a host whose remaining bytes divided by its measured rate
  exceeds the startup deadline (Switchyard), or replace a pod stuck pulling its image after max(90
  s, 2.5x its expected start) (podtrain).
hardware:
  - RunPod hosts (L40S, L4, RTX 4090)
hardware_features: []
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
bottleneck: latency/launch
related:
  - measured-network-cpu-aware-placement
  - fleet-simulator-replay-calibration
  - parallel-hedged-range-download-hydration
  - r2-hydrated-ephemeral-gpu-jobs
  - non-blocking-fleet-control-loop
  - overlap-engine-start-with-download
projects:
  - project: switchyard
    status: default
    date: 2026-10-10
    result: "simulator, unknown-hydration fixture (hidden 5 or 250 MB/s links): adaptive median 3,728
      burst tok/s at USD 0.9687 vs planned-hybrid 2,394 tok/s at USD 1.8785; burst target met in 2
      of 3 seeds vs 0 of 3"
  - project: other:podtrain
    status: default
    date: 2026-10-05
    result: unmeasured in aggregate; motivated by a 0.8B vLLM node at EU-RO-1 stuck 2+ min pulling after
      'expected ready in 85s'
lineage:
  origin: "Original to the project's fleet work. Switchyard: the project team directed it on
    2026-10-10 ('some things are unknowable when doing scheduling, e.g. network capacity or whether
    the image is cached... but they are discoverable'); Codex agents implemented it. podtrain:
    Claude Code session for the project team after a live stuck pull on 2026-10-06."
  credit:
    - the project team (direction)
    - Codex Switchyard agents
    - Claude Code (Bullet Train / podtrain sessions)
  confidence: high
  source_urls: []
---

## What it does

When a scheduler rents a GPU host, it cannot know in advance how fast that host's network is or whether the container
image and model are already cached there. Some hosts start in seconds; others crawl. Waiting for a bad host to finish
wastes the startup deadline and pays for idle GPU time. This technique watches a host while it hydrates, measures what
it actually delivers, and gives up on it early when the measured rate cannot meet the deadline, then learns from the
sample so later placements avoid that profile.

## How it works

### Switchyard: qualified bandwidth probes and rate-based release

**Counter windows.** Every successful agent `/state` read records a counter snapshot. A probe fetches another
snapshot and tries to qualify a window: it picks the most recent earlier snapshot that satisfies both a minimum elapsed
time and a minimum number of new received bytes, within `maximum_window_s`. After accepting a sample it keeps only the
endpoint as the next baseline, so successive windows never overlap. History is capped at 256 snapshots.
`HostProbe.volume_bytes_per_s = received_bytes / (at_s - started_s)`.

**Counter hygiene.** Two snapshots match only if their ordered counter sources and declared totals agree and every
individual channel is nondecreasing. A source change, total change, rollback in any channel, backwards timestamp,
nonfinite time or empty counter set resets the window. Matching happens per channel before summing, because summing
first would hide one channel's rollback behind another's progress. Model counters use `bytes_downloaded`/`bytes_total`
(which can decrease when an attempt is rolled back); artifact counters use `network_bytes_downloaded`, which includes
retries. Cumulative rate fields from the agent are diagnostic only.

**Remaining bytes are a separate measurement.** Bandwidth uses wire bytes; progress uses retained or verified bytes.
A `Ready` artifact counts its full total (a cached artifact may report zero wire and zero verified bytes, so completion
comes from its phase). A non-ready trusted artifact counts its `storage_written_bytes` (capped at its total) or proved
verified bytes if larger. Retrying streams expose no retained progress, so the controller uses only proved verified
bytes as a lower bound and sets `remaining_bytes_known = false`. Wire volume never counts as completion.

**Refresh and learning.** The adaptive controller asks for another probe every `reprobe_interval_s` while a host is
hydrating or initializing with bytes remaining and no probe pending; a failed fetch still records its attempt time so
retries are rate-limited. A sample is fresh if its endpoint is not in the future, its age is at most `maximum_age_s`,
its window and payload meet policy, and its rate equals payload over window. Each host's newer fresh endpoint updates
per-profile EWMA beliefs once (`learning_rate`): bandwidth, uncached bytes, cache-hit rate. Learned estimates stay as
placement priors after a sample ages out.

**Release rule.** A host is released when all hold: a fresh sample, `remaining_bytes_known: true`, positive remaining
bytes, measured rate below `minimum_hydration_bytes_per_s`, and `remaining_bytes / rate > maximum_startup_s`. A host
whose transfer already finished cannot trip this rule while its engine initializes. Independently, any non-ready host
is released once `controller_time - allocated_s > maximum_startup_s`, even with stale or missing evidence. The
cancelled profile is then temporarily avoided. Every decision is journaled with the observations and beliefs it used
(`agent-observations.ndjson`, `host-probes.ndjson`, `scheduler-decisions.ndjson`).

### podtrain: stuck image pulls

podtrain's fleet planned container starts on the median start time per (site, GPU). On 2026-10-06 a Qwen3.5-0.8B vLLM
node at EU-RO-1 sat over 2 minutes in "pulling image" after "expected ready in 85s". That (site, GPU) had vLLM image
starts of 8-33 s on hosts with the image and 135-206 s on hosts without, and the median (27 s) hid the pulls. Commit
[revision omitted] switched planning to the mean, and a pod with no agent after `max(90 s, 2.5 x its expected container start)` is
replaced at another site (from a shared move budget), with its wait recorded as a start sample.

## Why it fits the hardware and the model

Small-model serving on rented GPUs is dominated by startup: downloading the image and weights takes longer than
answering the requests. Network capacity varies widely between hosts of the same GPU type, and whether the image is
cached is invisible before the pull. Measuring the host's own transfer counters is the only reliable signal, and it
arrives early enough to cut losses.

## Results

| project | conditions | result |
|---|---|---|
| Switchyard | simulator stress fixture: extra uncached transfers over hidden 5 or 250 MB/s links, controller starts from the original profile priors, 3 seeds | adaptive median 3,728 burst output tok/s at USD 0.9687 vs planned hybrid 2,394 tok/s at USD 1.8785 (about 56% more throughput, 48% less rental cost); burst target met 2/3 seeds vs 0/3 |
| podtrain | live fleet | no aggregate measurement; start-time distribution 8-33 s (image cached) vs 135-206 s (not) on one site/GPU; podtrain's vLLM timing notes record image pulls of up to 241 s (the last three 4B starts on RTX 4090s spent 96-241 s; EU-CZ-1 hosts took 227-241 s to start the container) |

Three simulator seeds demonstrate the mechanism but do not establish tail reliability. Earlier Switchyard 2B releases
lacked the probe and decision evidence needed to identify their cause, and the doc says so.

## Tradeoffs and pitfalls

- Retrying streams inflate wire counters past the transfer total; never use wire bytes as progress.
- Extracted or unpacked bytes are a different byte domain from compressed transfer bytes; do not mix them in one
  remaining-bytes estimate.
- Match counter snapshots per channel before summing, or a rollback on one channel hides behind progress on another.
- Frequent polling can shrink the usable window (256-snapshot history) and delay qualification.
- The scheduler never requests a probe in the same decision that releases the host.
- Planning on the median start hides the slow mode of a bimodal distribution (cached vs uncached image); podtrain moved
  to the mean.
- The simulator's active probe model does not model competition for transfer capacity, while live measurements are
  passive observations of real hydration.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Host placement by measured object-store throughput and single-thread CPU speed](<./measured-network-cpu-aware-placement.md>)
- [Deterministic GPU-fleet simulator calibrated by cloud replay](<./fleet-simulator-replay-calibration.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<../methodology/r2-hydrated-ephemeral-gpu-jobs.md>)
- [Keep provisioning and host-state reads off the routing loop (background tasks with pending-capacity intents)](<./non-blocking-fleet-control-loop.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)

<!-- END GENERATED REFERENCES -->
