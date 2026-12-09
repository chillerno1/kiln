---
id: fixed-batch-window-bounded-queue
name: Fixed short batch window with bounded queue and batch bounds
category: prefill-batching
secondary_categories:
  - serving-system
summary: The native engine waits a fixed 2 ms after the first arrival to gather concurrent requests
  into one batch, drains a bounded 64-job queue, and uses fixed batch (8) and context bounds from
  config instead of a startup memory-profiling pass.
hardware:
  - RTX 5090 (sm_120)
  - L4 (sm_89)
  - RTX 4090 (sm_89)
hardware_features: []
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: other
related:
  - merged-decode-left-padded-kv
  - conservative-kv-admission-no-preemption
  - fixed-kv-byte-budget-skip-profiling
  - flat-token-budget-continuous-batching
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: launch to first token 0.840 / 1.596 / 4.454 s and 16-call burst 601 / 551 / 342 tok/s for
      0.8B / 2B / 4B, BF16, RTX 5090
lineage:
  origin: Original to Switchyard's native Candle engine (Codex agents for the project team); no
    outside source cited.
  credit:
    - Codex agents (switchyard)
    - the project team
  confidence: medium
  source_urls: []
---

## What it does

A small batch-at-a-time engine needs some rule for when to start a batch. Switchyard's native engine (Rust +
Candle, before the hand-written CUDA engine) uses a fixed collection window: after the first request arrives,
the batching thread keeps draining the job channel for up to 2 ms, then runs prefill for whatever it gathered
and merges those rows into decode. The job channel holds at most 64 jobs, and a batch holds at most 8 requests
at a bounded context, all set in config.

## How it works

- A bounded channel (64 jobs) between the HTTP layer and the engine thread gives backpressure instead of an
  unbounded in-memory queue.
- The engine thread blocks for the first job, then drains more for up to 2 ms or until the batch bound (8).
- The gathered set is prefilled and joins the running decode batch (see [merged-decode-left-padded-kv](<./merged-decode-left-padded-kv.md>)).
- Context bound, batch bound and host weight-buffer limit come from `configs/engine/models.json`:

| Model | Context bound | Batch bound | Host weight buffer limit |
|---|---:|---:|---:|
| Qwen3.5 0.8B | 128 | 8 | 4 GiB |
| Qwen3.5 2B | 128 | 8 | 8 GiB |
| Qwen3.5 4B | 128 | 8 | 12 GiB |

Because these bounds fix memory use, no vLLM-style profiling pass runs at startup. The doc is explicit that
these bounds do not set a hard GPU allocator cap or reserve a paged KV pool.

## Why it fits the hardware and the model

Small models on one GPU are weight-read bound at low batch, so gathering even a few concurrent requests into one
batch amortizes each weight read across rows. 2 ms is short next to a first-token time of hundreds of
milliseconds, so the wait costs little latency. The fixed bounds suit a fleet that cold-starts often, where a
profiling pass would add seconds to every launch.

## Results

From the integrated fleet receipt on an RTX 5090 (BF16, CUDA 13.4, driver 615.71.09, fresh process per model,
32 tokens per request, at most 8 admitted per batch):

| Model | Client listener ready | Launch to first streamed token | 16-call burst output tok/s |
|---|---:|---:|---:|
| 0.8B | 0.709 s | 0.840 s | 601 |
| 2B | 1.467 s | 1.596 s | 551 |
| 4B | 4.307 s | 4.454 s | 342 |

The same fixed bounds also served the native engine's cloud runs on L4 (0.8B, 2B) and RTX 4090 (4B) in
switchyard's router and simulation receipts (`docs/native-router-observations.md`, `docs/native-cloud-simulation.md`);
those receipts do not isolate the batch window either. A separate Ubuntu CUDA 13.0 receipt measured 0.970 / 1.829 / 4.161 s first token and 631 / 550 / 325 tok/s
bursts. These are single samples that include engine queuing; they do not isolate the batch window.

## Tradeoffs and pitfalls

- Batch 8 caps throughput at high concurrency. The later switchyard-cuda engine with flat token-budget
  continuous batching served 5,554 tok/s at 64 in flight on an RTX 5090, against 282 tok/s for this native
  engine (run there with BF16 and 32 requests per batch; see [flat-token-budget-continuous-batching](<./flat-token-budget-continuous-batching.md>)), which is
  why the design was superseded for throughput.
- A fixed window is a guess: under bursty load it adds latency for no gain when requests arrive alone.
- Context bound 128 is a test configuration, not a serving limit.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Merge varied-length prefills into one decode batch with left-padded KV](<./merged-decode-left-padded-kv.md>)
- [Conservative KV admission: reserve prompt plus max output, no preemption](<./conservative-kv-admission-no-preemption.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [Flat token-budget continuous batching step](<./flat-token-budget-continuous-batching.md>)

<!-- END GENERATED REFERENCES -->
