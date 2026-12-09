---
id: conservative-kv-admission-no-preemption
name: "Conservative KV admission: reserve prompt plus max output, no preemption"
category: prefill-batching
secondary_categories:
  - kv-cache
  - serving-system
summary: Admit a request only when its prompt plus its hard output limit (max_tokens) fits the KV
  budget, so a running sequence is never preempted or recomputed for memory; output-length estimates
  feed planning only, never memory safety.
hardware:
  - any
hardware_features: []
model_features:
  - fixed-size recurrent state per request (hybrid GDN models)
models:
  - Qwen3.5 0.8B-4B
bottleneck: VRAM capacity
related:
  - flat-token-budget-continuous-batching
  - fixed-kv-byte-budget-skip-profiling
  - paged-kv-16-token-blocks-refcounted
  - fixed-batch-window-bounded-queue
projects:
  - project: switchyard
    status: default
    date: 2026-10-10
    result: design rule, unmeasured; doc notes lower memory admission can cut throughput even with spare
      compute
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: carried into pocket-engine src/sched.rs (218657c), which still admits this way
lineage:
  origin: Original design rule in Switchyard (Codex agents for the project team), written as a
    deliberate contrast to vLLM's growing reservations with preemption; vLLM's optimization guide is
    cited in the same doc.
  credit:
    - Codex agents (switchyard)
    - the project team
    - vLLM project (the contrasting design)
  confidence: medium
  source_urls:
    - https://docs.vllm.ai/en/latest/configuration/optimization/
---

## What it does

When a request arrives, the scheduler reserves KV capacity for `input_tokens + max_output` (the hard generation
limit the client asked for, or the server default), not for the tokens it expects to generate. If that does not
fit in the remaining budget the request waits. Once admitted, a request runs to its end: the engine never has to
evict or swap out a running sequence and recompute it later because the cache filled up.

## How it works

Switchyard applies the same rule in three places:

- The fleet simulator and the live router (`switchyard-sim`, `switchyard-live`) charge every admitted request
  `input_tokens + max_output` against a configured `kv_tokens` budget. `kv_tokens` is the capacity after weights
  and persistent allocations; the simulator does not compute bytes per token itself. A learned p90 output
  length is used for capacity forecasts only.
- switchyard-cuda ([revision omitted]) reserves paged KV blocks for prompt + `max_tokens` at admission.
- The native Candle engine bounds context and batch size by fixed config (see
  [fixed-batch-window-bounded-queue](<./fixed-batch-window-bounded-queue.md>)), which is the same idea without paging.

pocket-engine, which started from switchyard-cuda, keeps the rule in `src/sched.rs`: "Admission reserves KV
blocks for the whole request, so nothing is ever preempted." For hybrid models it also reserves one
recurrent-state slot per request. `--max-seqs` caps concurrency on top.

Pseudo-code:

```
fn try_admit(req):
    need_blocks = ceil((req.prompt_len + req.max_tokens) / BLOCK)
    if free_blocks < need_blocks or free_state_slots == 0: return WAIT
    reserve(need_blocks); take_state_slot(); return RUN
```

## Why it fits the hardware and the model

It suits short-context, bounded-output serving where `max_tokens` is close to what is generated, and engines
that want simple, predictable memory. For hybrid Gated DeltaNet models the per-request recurrent state is a
fixed size anyway, so the only growing allocation is the attention KV.

It fits badly when clients send large `max_tokens` and stop early, or at very long contexts: at 256K
context the reservation alone caps concurrency.

## Results

No isolated measurement. Switchyard's architecture doc states the cost qualitatively: "Lower memory
admission can reduce throughput even when the service curve predicts spare compute capacity." The engines that
use the rule (switchyard-cuda, pocket-engine) beat vLLM at 64 requests in flight on short prompts; see
[flat-token-budget-continuous-batching](<./flat-token-budget-continuous-batching.md>) for those numbers, which do not isolate admission.

## Tradeoffs and pitfalls

- Wastes KV capacity when outputs end early; packs fewer requests than vLLM-style optimistic admission with
  preemption.
- The `kv_tokens` budget must already include activation, graph, adapter and safety headroom for the exact
  serving configuration; the rule is only as safe as that number.
- The simulator's rule does not model paged allocation, prefix sharing, growing reservations, fragmentation,
  sliding-window attention or per-layer KV sizes. Do not use it to predict those mechanisms.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Optimization and Tuning - vLLM](<https://docs.vllm.ai/en/latest/configuration/optimization/>)

## Related techniques

- [Flat token-budget continuous batching step](<./flat-token-budget-continuous-batching.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<../kv-cache/paged-kv-16-token-blocks-refcounted.md>)
- [Fixed short batch window with bounded queue and batch bounds](<./fixed-batch-window-bounded-queue.md>)

<!-- END GENERATED REFERENCES -->
