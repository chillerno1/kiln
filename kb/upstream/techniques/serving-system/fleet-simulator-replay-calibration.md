---
id: fleet-simulator-replay-calibration
name: Deterministic GPU-fleet simulator calibrated by cloud replay
category: serving-system
secondary_categories:
  - methodology
summary: An event-driven, deterministic simulator of a rented GPU fleet (startup, hydration, bounded
  queues, fluid capacity curves, token delivery, billing) that shows schedulers only what a real
  controller could see, is fitted to recorded cloud observations on declared training workloads, and
  is scored on held-out workloads against a 20% throughput / p95-TTFT gate, so scheduling policies
  can be compared and fuzzed without paying for GPUs.
hardware:
  - CPU (Intel Core i7-13700) for the simulator
  - RunPod L4, RTX 4090 for the calibration traces
hardware_features: []
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: other
related:
  - drain-forecast-elastic-scaling
  - conservative-kv-admission-no-preemption
  - non-blocking-fleet-control-loop
  - cancel-slow-starting-hosts
  - measured-network-cpu-aware-placement
  - announced-load-prewarm
projects:
  - project: switchyard
    status: default
    date: 2026-10-10
    result: 10,000-request runs in 731-1,159 ms p50 per policy on an i7-13700; 1,000 fuzz cases x 5
      policies = 5,000 simulations with 0 invariant failures
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "1,000-call bursts within +3.2% (0.8B L4), +1.8% (2B L4), +15.8% (4B RTX 4090) of cloud
      throughput; held-out gate failed 10 of 24 cases (worst: 4B mixed-length burst 172.7 simulated
      vs 73.4 tok/s cloud)"
lineage:
  origin: Original to Switchyard, requested by the project team ('write this hardware fleet simulator
    and then run some tests that mirror our workloads', 2026-10-10) and later ('transfer the
    behavior of the cloud we saw ... into the simulator', 2026-10-12). Codex agents designed it
    after reading Sarathi-Serve, Llumnix, ServerlessLLM and the vLLM optimization guide, and looked
    at the deterministic-simulation frameworks dslab, madsim and turmoil.
  credit:
    - the project team
    - Codex agents (Switchyard thread)
    - Sarathi-Serve, Llumnix and ServerlessLLM authors (design references)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2401.14351
    - https://arxiv.org/abs/2403.02310
    - https://arxiv.org/abs/2406.03243
    - https://docs.vllm.ai/en/latest/configuration/optimization/
    - https://github.com/madsim-rs/madsim
    - https://github.com/osukhoroslov/dslab
    - https://github.com/tokio-rs/turmoil
---

## What it does

Scheduling policies for a rented GPU fleet (when to buy hosts, where to route, when to cancel slow starts) are
expensive and slow to evaluate on real clouds: every experiment costs rent, and no two runs see the same hosts.
Switchyard's simulator replaces the cloud with a deterministic, event-driven model that runs 10,000 requests in
about a second on a desktop CPU, so policies can be compared on the same inputs and fuzzed over thousands of
generated workloads.

Two design rules make its results worth something. First, an information boundary: the scheduler sees only a
`FleetView` (what a live controller could observe), never the scenario's private truth such as each request's real
output length or a host's real bandwidth. Second, calibration with a held-out gate: parameters are fitted to
recorded cloud runs on declared training workloads and then scored on other workloads, and the report keeps the
failures.

## How it works

**Events.** Request arrivals, node readiness, node failures, probe completions and controller ticks sit in one
queue ordered by (timestamp, serial), so equal-time ordering is repeatable. GPU work advances to each event time;
all events at one timestamp are applied before a single controller decision, so a simultaneous burst produces one
observation instead of repeated queue copies. Completions inside a tick interval are computed from remaining work,
not rounded to the tick.

**Startup.** Startup picks restore or build by `build_probability`. With empirical samples it resamples one observed
end-to-end duration; otherwise it sums allocation, container, weight and engine priors with jitter (build uses 8x
that sum). Readiness is

```
ready = allocation_time + sampled_baseline_startup * startup_scale
        + additional_uncached_bytes / sampled_host_bandwidth
```

Visible phases are booting, hydrating, initializing, ready, ended. A scenario can override sampled host reality
(`host_reality`) while the controller keeps its prior, to test stale assumptions.

**Fluid GPU service.** Work is expressed in output-equivalent units:

```
prefill work = input_tokens * (1 - cached_fraction) * input_work_per_token
             + image_megapixels * image_work_per_megapixel
request work = prefill work + actual output tokens
```

A per-profile `curve` gives aggregate work units/s at selected ready-request counts (linear from zero to the first
point, interpolated, flat beyond the last; it may decrease under contention). Capacity is split by service weights.
Batches with more than one adapter apply `multi_adapter_factor`; adapters occupy LRU cache slots and a miss adds load
time. Every admitted request reserves `input_tokens + max_output` against `kv_tokens`. Warm nodes bill over the whole
window; elastic nodes bill from allocation, including startup and idle.

**Same engine, three uses.** Trace replay, a provider HTTP API (synthetic OpenAI-style streaming plus clock control,
so the real live controller can drive simulated pods), and a gauntlet that fuzzes generated workloads across all
five policies and checks invariants (request and output conservation, slot and memory bounds, nonnegative cost,
billing sums, valid timing, zero invalid actions). Fuzz failures save profiles, scenario and run data for exact
replay.

**Calibration.** `configs/calibration/native-cloud-observations.json` holds measured cloud request sizes, startup
samples, capacity traces and controller pauses. `calibrate --fit` fits only hot-single, reactive and planned-hybrid
cases; held-out comparisons reuse the saved parameters across seeds 7, 8, 9 and emit a residual table. Measured
serving calibrations are bound to a deployment SHA-256 over model repo and revision, weight artifact, GPU, engine
config including precision, runtime, static caches and hydration policy (price and scheduler settings excluded), so
a stale measurement is rejected before allocation.

## Why it fits the hardware and the model

A fluid model is enough for fleet questions (how many hosts, when, at what cost) because those are dominated by
startup times and aggregate throughput, which can be measured per (model, GPU, config). It is not a model of the
engine: it does not reproduce decode iterations, chunked-prefill budgets, preemption, tensor-parallel communication
or speculative acceptance. Workloads whose throughput depends on those mechanisms, such as mixed-length bursts on a
cohort-batched engine, fall outside it.

## Results

Software (docs/RESULTS.md, i7-13700, release build, 3 repetitions):

| Policy | 10,000-request wall time p50 | p95 |
|---|---:|---:|
| Warm only | 1,085 ms | 1,105 ms |
| Reactive | 731 ms | 741 ms |
| Cheapest elastic | 1,159 ms | 1,202 ms |
| Planned hybrid | 1,153 ms | 1,185 ms |
| Adaptive | 1,137 ms | 1,144 ms |

Seeded generative fuzzing: 1,000 cases from seed 42 x 5 policies, 5,000 simulations, no invariant failures; 240
fixed-trace comparisons all checked.

Calibration (docs/native-cloud-simulation.md, commit [revision omitted]; 33 workloads, 13,230 replayed requests, 0 invalid
decisions):

| Model / GPU, 1,000-call burst | Cloud tok/s | Simulated tok/s | Error | Cloud p95 TTFT | Simulated p95 TTFT |
|---|---:|---:|---:|---:|---:|
| 0.8B / L4 | 134.8 | 139.1 | +3.2% | 182.52 s | 176.97 s |
| 2B / L4 | 112.1 | 114.1 | +1.8% | 265.81 s | 265.97 s |
| 4B / RTX 4090 | 160.1 | 185.4 | +15.8% | 190.22 s | 165.64 s |
| 4B / RTX 4090, mixed-length burst | 73.4 | 172.7 | +135.2% | 14.46 s | 5.48 s |

The 20% held-out gate failed 10 of 24 cases per seed; the 14 passing cases include all three 1,000-call bursts.

## Tradeoffs and pitfalls

- The fluid model misses native prefill/decode cohort behavior and evolving prefix-cache occupancy, which is the
  likely cause of the +135% mixed-length error. Do not trust it for mixed-length workloads until that structure is
  added.
- Repeated seeds are not independent cloud samples; sequential startup samples gave identical results for seeds 7,
  8 and 9. They show reproducibility, not confidence intervals.
- If an empirical startup sample already includes downloading the image and weights, adding those bytes again as
  `additional_uncached_bytes` counts hydration twice. Use zero for an unchanged measured environment.
- Probes consume elapsed rental time in the model but do not compete for GPU or transfer capacity; provider-wide
  queue correlation and shared network contention are not modeled.
- Simulated policy gains (see [drain-forecast-elastic-scaling](<./drain-forecast-elastic-scaling.md>)) are directional until confirmed on the cloud.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ServerlessLLM: Low-Latency Serverless Inference for Large Language Models](<https://arxiv.org/abs/2401.14351>)
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](<https://arxiv.org/abs/2403.02310>)
- [Llumnix: Dynamic Scheduling for Large Language Model Serving](<https://arxiv.org/abs/2406.03243>)
- [Optimization and Tuning - vLLM](<https://docs.vllm.ai/en/latest/configuration/optimization/>)
- [madsim-rs/madsim](<https://github.com/madsim-rs/madsim>)
- [osukhoroslov/dslab](<https://github.com/osukhoroslov/dslab>)
- [tokio-rs/turmoil](<https://github.com/tokio-rs/turmoil>)

## Related techniques

- [Elastic scaling from drain forecasts and learned output length/capacity](<./drain-forecast-elastic-scaling.md>)
- [Conservative KV admission: reserve prompt plus max output, no preemption](<../prefill-batching/conservative-kv-admission-no-preemption.md>)
- [Keep provisioning and host-state reads off the routing loop (background tasks with pending-capacity intents)](<./non-blocking-fleet-control-loop.md>)
- [Cancel slow-starting hosts from measured hydration bandwidth and image-pull timeouts](<./cancel-slow-starting-hosts.md>)
- [Host placement by measured object-store throughput and single-thread CPU speed](<./measured-network-cpu-aware-placement.md>)
- [Pre-warm capacity from expected-load announcements and queue growth](<./announced-load-prewarm.md>)

<!-- END GENERATED REFERENCES -->
