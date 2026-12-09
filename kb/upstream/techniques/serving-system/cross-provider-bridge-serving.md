---
id: cross-provider-bridge-serving
name: "Bridge serving: fast-start provider answers first, sustained traffic moves to a cheaper node"
category: serving-system
secondary_categories: []
summary: Let a provider that restores fast (Modal GPU snapshots, 21-49 s for a 27B) take a model's
  first requests while a cheaper RunPod pod starts, race a pod immediately when Modal is building a
  snapshot instead of restoring one, and move steady traffic to the pod once it is ready; a same-day
  attempt to bridge with a different engine (llama.cpp answering for a vLLM entry) was reverted.
hardware:
  - Modal (A10, L40S, H100)
  - RunPod pods (A40, A6000, A100 80 GB, RTX 4090)
hardware_features:
  - Modal GPU memory snapshots
model_features: []
models:
  - Qwen3.8-27B
  - Qwen3-0.6B
  - Qwen3.5-0.8B
bottleneck: latency/launch
related:
  - announced-load-prewarm
  - gpu-memory-snapshot-restore
  - idle-tail-from-request-spacing
  - least-loaded-pool-routing-adapter-affinity
  - prebaked-compile-cache-per-gpu
  - cancel-slow-starting-hosts
projects:
  - project: other:bullettrain
    status: default
    date: 2026-10-08
    result: "live qwen3.8-27b, 96 concurrent for 7 min: 11,918 answers all 200; Modal (2 H100, 64 in
      flight) p50 2.0 s, the bridge moved steady traffic to two A40 pods at p50 5.0 s; before, v12's
      single A40 p50 132 s"
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: unmeasured
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: fixes a prod case where a cold qwen3-0.6b request hit a snapshot build (>300 s) and timed out
  - project: other:podtrain
    status: reverted
    date: 2026-10-04
    result: "reverted the same day (038b5d5): the project team did not want a llama.cpp answer handing
      over to vLLM"
lineage:
  origin: Original to Bullet Train / podtrain serving (Claude Code sessions for the project team),
    built on Modal's GPU memory snapshots. The cost split (Modal ~2.5x per active minute) comes from
    the Modal research note in podtrain.
  credit:
    - the project team
    - Pocket Model Main Dev session
    - Claude Code (Bullet Train sessions)
    - Modal (GPU memory snapshots)
  confidence: high
  source_urls:
    - https://modal.com/blog/gpu-mem-snapshots
---

## What it does

Two serving providers with opposite costs: Modal restores a saved, already-initialized engine from a GPU snapshot in
tens of seconds but costs about 2.5x as much per active minute; a RunPod pod is cheap to keep but takes minutes to
start a large model. Bridge serving uses each for what it is good at. Modal answers cold requests; if traffic keeps
coming, a pod starts in the background and steady traffic moves to it, while Modal finishes its in-flight requests
and idles out. A second rule covers the case where Modal itself is slow (building rather than restoring a snapshot):
a pod races it, and whichever answers first wins.

## How it works

**Bridge ([revision omitted]).** A model marked `serve.steady: pod` (qwen3.8-27b) keeps its Modal app for cold starts. The keeper
starts a pod node when requests have kept coming to its Modal node for `serve.bridge.after_s` (180 s, with no gap over
60 s), or when an endpoint's announced expect window outlasts a pod's start. Once the pod is ready, the Modal node's
endpoints move to it; in-flight requests finish on Modal, and Modal's idle tail expires. Events: node `bridge`,
`bridged`, `bridge_failed`; endpoint `moved`. Main Dev's rationale (2026-10-08): a Modal L40S covers its cost at about
85% busy, an A6000 pod at 30%.

**Queue fallback ([revision omitted]).** If a request has waited at Modal for `fallback_s` (20 s by default, settable per
endpoint) and no container has started, the router also starts a RunPod node and sends the request to whichever answers
first. If the pod wins the endpoint moves to it; if Modal wins the pod is released. To tell Modal's queue from a booting
container, Modal containers write their start to a Modal Dict (`bt-starts`). Every start is logged (container,
fallback, `fallback_won` / `fallback_dropped`, answered, with the start's kind, GPU, $/h, queue and boot seconds) in a
Starts table exposed as `GET /v1/starts`.

**Build fallback ([revision omitted]).** A cold request to qwen3-0.6b on prod landed on an A10 that had no snapshot yet: Modal
started a container within 6 s, so the queue rule never fired, but the container was building its snapshot (over
300 s) and the request timed out. Builds take 150-370 s and a RunPod node 45-150 s, so the pod now races as soon as the
container reports it is building (`serve.fallback_on_build`, default on; `fallback_s: 0` turns both rules off). Pods
used for the race run on GPUs with a baked compile cache.

**Rejected: a different-engine bridge ([revision omitted], reverted in 038b5d5).** On 2026-10-04 podtrain let a llama.cpp entry
(BF16, serving in about 30 s) answer for a vLLM entry while the vLLM node took its 1-4 minutes to start; requests went to
whichever served first and the bridge ended `IDLE_S` after the vLLM node came up. the project team removed it the same day: he did
not want a llama.cpp answer handing over to vLLM, and the vLLM node itself had to start fast. The bridge that stuck
keeps the same engine on both sides.

## Why it fits the hardware and the model

Large models are where the start-time gap is widest. For Bullet Train's 27B models a Modal snapshot restore on an H100
took 21-49 s (median 35 s), while a RunPod pod start was 430-471 s on A100 80 GB: about 215 s to download 59 GB at
~300 MB/s plus about 250 s of vLLM engine initialization (memory profiling and CUDA-graph capture). Those two figures
come from two models of equal quality: Qwen3.8 27B had a Modal snapshot app and Qwen3.6 27B did not (dogfood v12: 430 s
vs 49 s). Snapshots also fail sometimes (about 1 restore in 8 fell back to a 2-4 minute start), which the fallback race
covers.

## Results

| measurement | conditions | result |
|---|---|---|
| bridge under load | live qwen3.8-27b, 96 concurrent batch requests for 7 min after 8 concurrent for 4 | 11,918 answers, all HTTP 200, no 429; Modal capped at 2 H100s (64 in flight) answered at p50 2.0 s (first token 1.0 s); router queue started two pods, the bridge moved steady traffic, two A40 pods answered at p50 5.0 s (first token 2.4 s); before: v12's single A40 at p50 132 s |
| start times | 27B, cold | Modal snapshot restore 21-49 s (median 35 s); RunPod pod 430-471 s on A100 80 GB; same pod start on RTX PRO 6000 136 s |
| build fallback | qwen3-0.6b prod incident | before: >300 s build, request timed out; snapshot builds 150-370 s vs pod 45-150 s (commit [revision omitted]); podtrain's Modal research recorded L40S snapshot-building starts of 146 and 234 s with caches baked and 304 and 349 s with nothing baked |
| restore reliability | Modal snapshots (Alpha), podtrain research note | about 1 restore in 8 fell back to a 2-4 min full start |

## Tradeoffs and pitfalls

- Modal costs about 2.5x per active minute and the same multiple per idle minute; the bridge only pays off when the
  pod takes over sustained load, so `after_s` must be long enough that short bursts never start a pod.
- A Modal container that started is not a Modal container that will answer soon: a snapshot build looks like a started
  container, so the router needs the start kind (restore vs build) to decide.
- Snapshots and Modal Volumes do not mix (a restore failed walking a Volume path the snapshot had seen).
- Bridging across engines (llama.cpp to vLLM) gives users answers from a different engine for the same model name;
  the project team rejected it.
- Every deploy and Modal runtime update re-pays 2-3 snapshot builds per GPU type, which is exactly when the build
  fallback fires.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GPU Memory Snapshots: Supercharging sub-second startup](<https://modal.com/blog/gpu-mem-snapshots>)

## Related techniques

- [Pre-warm capacity from expected-load announcements and queue growth](<./announced-load-prewarm.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Short serving idle tail lengthened by observed request spacing](<./idle-tail-from-request-spacing.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Cancel slow-starting hosts from measured hydration bandwidth and image-pull timeouts](<./cancel-slow-starting-hosts.md>)

<!-- END GENERATED REFERENCES -->
