---
id: shared-gpu-host-multi-endpoint
name: Several model endpoints and replicas resident on one GPU allocation
category: serving-system
secondary_categories:
  - multi-gpu
  - offload-memory
summary: Plan one rented GPU as a fixed set of independent engine processes (different small models
  or replicas), each with a GPU memory reservation and a planning compute fraction, hydrated, billed
  and released as one host, so a single warm GPU serves several small models.
hardware:
  - RTX 5090 (local validation)
  - hypothetical 24 GiB GPU (scheduler scenarios)
hardware_features:
  - one CUDA device shared by several processes (no MPS or MIG partitioning)
model_features:
  - small models that use a fraction of one GPU's memory and compute
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
bottleneck: VRAM capacity
related:
  - llama-cpp-router-multi-model
  - runtime-env-from-object-storage
  - prebaked-compile-cache-per-gpu
  - vram-budget-planning-and-fit-checks
  - least-loaded-pool-routing-adapter-affinity
  - fleet-simulator-replay-calibration
  - drain-forecast-elastic-scaling
projects:
  - project: switchyard
    status: default
    date: 2026-10-12
    result: "Two F32 Qwen3.5 engines on one RTX 5090: first content 16.799 -> 3.262 s (0.8B) and 17.601
      -> 5.836 s (2B) with hydrated CUDA caches; first-request TTFT ~9.4 s -> 63-66 ms"
lineage:
  origin: "Original to Switchyard: requested by the project team on 2026-10-12 ('launch multiple
    models on the same GPU ... one warmed-up pod, like an A100'), implemented by Codex agents."
  credit:
    - the project team (direction)
    - Codex agents (implementation)
  confidence: high
  source_urls: []
---

## What it does

Small models (0.8B to a few B parameters) use a fraction of a modern GPU. Renting one GPU per model per endpoint wastes
most of it, and each extra GPU pays its own cold start. the project team asked for one warmed-up pod that serves several models.

Switchyard's shared host plans let one GPU allocation host several independent engine processes, each exposed as its
own endpoint (different base models, or replicas of one). The scheduler treats them as separate endpoints for routing
but provisions, hydrates, bills and releases the host once.

## How it works

**Plan.** A host plan in `topology.host_plans` lists endpoints, each with:

- `gpu_memory_bytes`: its reservation for weights, KV/prefix caches, adapters and workspace. The sum plus a host margin
  must fit the device's memory.
- `compute_fraction`: the share of that profile's solo service capacity it is planned to get. The simulator and
  scheduler multiply it by `contention_factor` (for example 0.8) to estimate capacity on a shared device. Fractions sum
  to at most one.

Example from the scenario config: two replicas `a-0`, `a-1` at 6 GiB and 0.3 each, and `b-0` at 8 GiB and 0.4, with
contention factor 0.8.

**Provision.** Requesting any member provisions the whole plan; pending allocations forecast every resident endpoint,
so the scheduler does not double-provision siblings. Rent is accounted once per physical host.

**Hydrate and launch.** The live adapter publishes a versioned `HostTicket`. The host agent hydrates the immutable
runtime and components once, shares model files by artifact identity, and launches one native engine per endpoint on
local ports 8100-8131. Runtime, model and cache transfers share one host-wide semaphore (20 permits total, not 20 per
model). Each model starts as soon as its own dependencies are ready, so a small model can serve while a larger one is
still loading. Requests arrive at authenticated paths such as `/endpoints/a-0/v1/chat/completions` and are proxied;
`/state` and `/endpoints/{id}/state` expose per-endpoint startup telemetry.

**Caches.** Immutable baked cache seeds (CUDA/compile caches) are shared by artifact identity and copied into each
endpoint's private writable cache directory, so one engine can never mutate another's seed or writable cache.
Compatibility keys keep runtime, model and GPU-architecture requirements. Prefix/attention state stays in each live
engine's GPU memory and is not a hydration artifact.

**Release.** The host is released only when every sibling is idle; a host fault takes down all its endpoints, and
the regression suite covers both.

## Why it fits the hardware and the model

The payoff is cold-start amortization and memory packing on GPUs much larger than the models: one 32 GB RTX 5090 or 80
GB A100 can hold several sub-4B engines with their KV caches. Compute is not partitioned (no MPS or MIG), so the
technique fits endpoints whose combined load is well under one GPU's capacity, which is the common case for a long tail
of small, rarely busy models.

## Results

Local validation on an RTX 5090, two F32 Qwen3.5 engines served concurrently from fresh hydrated destinations, timed
from local agent launch, same agent and engine binaries for both launches:

| Model | HTTP available, empty cache | First content, empty cache | HTTP available, hydrated CUDA cache | First content, hydrated CUDA cache |
|---|---:|---:|---:|---:|
| Qwen3.5 0.8B | 7.305 s | 16.799 s | 3.199 s | 3.262 s |
| Qwen3.5 2B | 8.224 s | 17.601 s | 5.770 s | 5.836 s |

Hydrated caches cut the initial request's TTFT from about 9.4 s to 63-66 ms in these two samples. Each launch completed
two initial streamed calls and sixteen mixed-burst calls, and greedy output digests matched within each model across
single and batched requests (a repeatability check, not parity against another runtime). The live adapter contract test
routed 32 calls across two endpoints while journaling and terminating one allocation.

These timings use loopback HTTP, warm source files and installed CUDA libraries; they exclude cloud allocation and do
not establish R2 or RunPod performance.

## Tradeoffs and pitfalls

- Compute fractions are planning estimates, not enforced partitions. Actual contention must be measured for the model
  mix and hardware; the simulator does not model cross-process kernel contention or a coupled host-wide hydration
  bandwidth limit.
- No GPU weight sharing between replicas: two replicas of one model hold two copies of its weights.
- Fixed residency: adding or removing a model replaces the host. One GPU (CUDA ordinal 0) per host plan.
- Separate processes are not a security boundary between untrusted tenants.
- Cache bake jobs still need a standalone allocation; a shared host plan does not bake.
- Agents published before the feature do not understand host tickets; a deployment must pin a newly built agent binary
  and its SHA-256.
- Solo cold-start timings do not predict shared-host cold starts; calibrate from the intended resident mix.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [llama.cpp router mode serving several GGUF models with projectors from one endpoint](<./llama-cpp-router-multi-model.md>)
- [Ship the Python/vLLM runtime env from object storage instead of a large image](<./runtime-env-from-object-storage.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Deterministic GPU-fleet simulator calibrated by cloud replay](<./fleet-simulator-replay-calibration.md>)
- [Elastic scaling from drain forecasts and learned output length/capacity](<./drain-forecast-elastic-scaling.md>)

<!-- END GENERATED REFERENCES -->
