---
id: measured-network-cpu-aware-placement
name: Host placement by measured object-store throughput and single-thread CPU speed
category: serving-system
secondary_categories:
  - hardware-os
summary: Place cold-starting serving nodes on rental sites and hosts that have measured fast
  object-store (R2) downloads and fast single-thread CPUs, because start time is dominated by the
  download pipe and by Python import time, which tracks single-thread speed, and neither correlates
  with GPU price.
hardware:
  - RunPod hosts (H100, H200, B200, A100, A40, L40S, RTX PRO 6000, RTX 3090/4090/5090)
hardware_features:
  - single-thread CPU speed (desktop Ryzen vs data-center Xeon/EPYC)
  - host network bandwidth to Cloudflare R2
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-4B (vLLM start-time studies)
bottleneck: other
related:
  - cancel-slow-starting-hosts
  - overlap-engine-start-with-download
  - parallel-hedged-range-download-hydration
  - runtime-env-from-object-storage
  - preimported-forkserver-engine-core
  - trim-python-imports-startup
  - fleet-simulator-replay-calibration
  - non-blocking-fleet-control-loop
projects:
  - project: other:podtrain
    status: default
    date: 2026-10-05
    result: "23 hosts: vLLM import 5.1 s on a Ryzen 9 7950X RTX 4090 host vs 6.5-13.4 s on Xeon/EPYC
      hosts incl. every H100/H200/B200; env download 16-316 MB/s in the sweep, only 2 of 23 above
      300 MB/s"
  - project: other:podtrain
    status: superseded
    date: 2026-10-01
    result: Threshold 280 -> 200 MB/s admitted Montreal (248) and Sweden (216); 0.8B/2B/4B llama.cpp
      entries ready in 25/36/58 s; probe pods about $0.003 each, at most once per site every 15 min;
      predicted 25.4 s vs actual 27.0 s for a volume start
  - project: other:bullettrain
    status: default
    date: 2026-10-08
    result: unmeasured in aggregate; quotes predict start as container + agent start + max(all bytes /
      speed, first bytes / speed + engine start) + engine finish, from learned per-data-center
      speeds (3-day medians) and per-(image, data center, GPU) container-start means
lineage:
  origin: Original to podtrain / Bullet Train (Claude Code sessions for the project team), derived
    from the 2026-10-05 host sweep and per-start timing logs.
  credit:
    - Claude Code sessions for the project team (sweep, analysis, placement)
    - the project team
  confidence: high
  source_urls: []
---

## What it does

When a serving node starts on a rented GPU, most of the wait is not the GPU. It is the host's network pulling the
runtime and weights from object storage, and the host's CPU importing Python and vLLM. A sweep of RunPod hosts on
2026-10-05 showed that both vary widely and neither follows GPU price. The fastest-starting hosts were consumer
RTX 4090/5090 boxes in EU-RO-1 with desktop Ryzen CPUs and fat pipes, at about a fifth of an H100's hourly price.
Placement therefore ranks offers by measured download speed and expected start time, learned per site and host from
earlier starts, rather than assuming expensive means fast.

## How it works

The sweep (`examples/bench/host_sweep.py`) creates one short pod per (GPU type, site) in stock: 35 offers, 23
measured, 12 gone by creation. Each pod pulls the base image plus vLLM's environment (3.57 GB) through the podtrain
agent, times `import vllm.entrypoints.openai.api_server` twice, and runs a fixed single-thread Python loop as a CPU
speed probe. Rows go to `docs/notes/data/hostsweep-2026-10-05.jsonl`.

The fleet then uses what it learns:

- Per-site and per-host download medians from every real start. Hosts deliver 115-1,030 MB/s to R2, which matches
  Cloudflare's own speed test from the pod, so the pod's network is the limit, not R2.
- Image strategy per offer: predict both the base image (`runpod/pytorch`, up in 4-18 s everywhere measured) with the
  vLLM env from R2, and the full vLLM image where it is learned to be cached on the host (3.7-9 s there, 74-311 s where
  it is not), and take the faster.
- CPU speed shows up in the learned container-start and import times, so desktop-CPU hosts rank higher.

Bullet Train's RunPod provider (`docs/providers.md`) turns these signals into a predicted time to ready per quote:

```
predicted start = container start + agent start
                + max(all bytes / site speed, first bytes / site speed + engine start)
                + engine finish
```

The `max` term is there because the engine starts once its first bytes land and overlaps the rest of the download
(see [overlap-engine-start-with-download](<./overlap-engine-start-with-download.md>)). Three things are learned per cloud. Data-center download speed comes from
every node that downloads at least 2 GB, plus probe pods for data centers that have stock but no recent measurement
(one cheap pod each, about 40 s and $0.003, at most two at a time); speeds are 3-day medians, and a data center never
measured does not qualify for a minimum-speed requirement, which serving sets, so serving nodes never land on an
unknown network. Container start is kept per (image, data center, GPU) as the mean of recent starts, because a data
center's hosts either have the image cached (seconds) or pull it (minutes) and a median hides the pulls. Stock
frequency is a decayed in-stock rate per (data center, GPU) from a free availability query every minute.

The earlier podtrain fleet (2026-10-01, Bullet Train session ad6b8b49) used a placement ladder instead of a hard
speed cut-off, after a 280 MB/s floor left most requests unplaced: first a site holding a filled network volume, then a
site measured at 200 MB/s or more from R2, then any site with stock, with unmeasured sites assumed to run at 150 MB/s;
within a rung the fastest predicted start won, then the better GPU, then the lower price. Network volumes were later
removed because they pinned pods to their data centers (see [parallel-hedged-range-download-hydration](<./parallel-hedged-range-download-hydration.md>)).

## Why it fits the hardware and the model

Python import is single-threaded and dominated by module loading and bytecode execution, so it scales with per-core
speed and boost clock. A desktop Ryzen 9 7950X out-boosts data-center Xeon Platinum and EPYC parts that ship with every
H100, H200 and B200 host. The network is a property of the site and the host's NIC provisioning, not of the GPU. For
small models (0.8B-4B) whose weights are a few GB, start time is mostly env download plus imports, so these two host
properties decide cold-start latency. For large models the weight download dominates and the network term matters even
more.

## Results

Host sweep, 2026-10-05 (selected rows from `vllm-timings.md`):

| GPU | Site | $/h | Env MB/s | vLLM import | Python loop | CPU |
|---|---|---:|---:|---:|---:|---|
| H100 80GB | EUR-NO-2 | 3.49 | 316 | 6.6 s | 0.177 s | Xeon Platinum 8462Y+ |
| H200 | US-NC-1 | 4.59 | 298 | 6.6 s | 0.200 s | Xeon Platinum 8568Y+ |
| RTX 4090 | EU-RO-1 | 0.74 | 171 | 5.1 s | 0.156 s | Ryzen 9 7950X |
| H100 80GB | four sites | 3.49 | 136-144 | 7.2-7.6 s | 0.18-0.34 s | Xeon 8470/8468, EPYC 9554 |
| RTX 3090/4090 | EU-CZ-1 | 0.50-0.74 | 90-97 | 10.6-13.4 s | 0.30 s | EPYC 7C13/7763 |
| H100 80GB | AP-JP-1, US-MO-1, US-NE-1 | 3.49 | 63-81 | 6.5-11.9 s | 0.17-0.36 s | Xeon 8460Y+/8470 |
| B200 | US-NC-2 | 6.79 | 51 | 11.9 s | 0.302 s | Xeon 8568Y+ |
| A100 SXM 80GB | US-MD-1 | 1.59 | 16 | 8.6 s | 0.346 s | EPYC 7742 |

Findings recorded in the doc: vLLM import time follows single-thread CPU speed (fastest loop, fastest import on the
7950X). Only two of 23 hosts beat 300 MB/s. Most H100s delivered 100-155 MB/s and some 63-81. The EU-RO-1 RTX
5090/4090 hosts measured 427-767 MB/s median over 33 earlier starts, though this one sweep sample read 171.

End-to-end starts after the startup rebuild show the spread (seconds from pod-create): RTX 5090 in EU-RO-1 reached
first token in 41.6-41.8 s at 819-909 MB/s, while an L40S in EUR-IS-2 took 116.0 s at about 115 MB/s. No aggregate
before/after number for the placement policy itself was recorded.

## Tradeoffs and pitfalls

- One sample per host is noisy. The EU-RO-1 sweep sample (171 MB/s) was far below that site's 33-start median. Keep
  learned medians rather than single probes.
- Network tails matter as much as medians. A separate EUR-IS-2 host had a 145 s body-await outlier on one 128 MiB
  range. Placement penalties help, but a range downloader with hedging and slow-host cancellation is still needed.
- Desktop-class hosts can have less stock and less reliability. Placement should prefer them, not require them.
- Keep one learned site-speed model for everything that rents pods. podtrain's training runner (`site_stats()` from
  `calibration.yaml` setup records) and its inference fleet (`site-speeds-v2`) kept two, so a slow site learned by one
  was invisible to the other and every placement fix had to be made twice; the 2026-10-06 rearchitecture proposal
  (`docs/notes/rearchitecture-proposal.md`) made one shared placement library its first step, and Bullet Train's
  provider layer is where that landed.
- A hard minimum-speed floor can leave nothing placeable when the fast sites are sold out (280 MB/s admitted no site
  most of the time on 2026-10-01). A ladder that falls back to slower measured, then unmeasured, sites keeps requests
  moving, while serving can still refuse unmeasured networks.
- RunPod's HTTP proxy adds 3-4 s normally and 47-112 s at worst, independent of host choice. A direct TCP port with
  TLS removes that.
- The vLLM API process's own Python (about 16 s) hides behind the download only when the vLLM image is already cached
  on the host, another reason to learn per-host image-cache hits.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Cancel slow-starting hosts from measured hydration bandwidth and image-pull timeouts](<./cancel-slow-starting-hosts.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [Ship the Python/vLLM runtime env from object storage instead of a large image](<./runtime-env-from-object-storage.md>)
- [Fork the engine core from a pre-imported process before CUDA init](<./preimported-forkserver-engine-core.md>)
- [Trim Python import cost at engine start (unchecked-hash bytecode, serve-only entrypoint, lazy Inductor)](<./trim-python-imports-startup.md>)
- [Deterministic GPU-fleet simulator calibrated by cloud replay](<./fleet-simulator-replay-calibration.md>)
- [Keep provisioning and host-state reads off the routing loop (background tasks with pending-capacity intents)](<./non-blocking-fleet-control-loop.md>)

<!-- END GENERATED REFERENCES -->
