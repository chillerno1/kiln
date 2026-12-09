---
id: tokenizer-parity-probe
name: Tokenizer parity probe via /tokenize before routing
category: serving-system
secondary_categories:
  - methodology
summary: Before the first real call to a new endpoint, the scheduler compares its own CPU-side
  prompt token count with the engine's /tokenize answer for the same chat; a mismatch fails the
  endpoint, which guards tokenizer and chat-template correctness without a GPU readiness decode.
hardware:
  - any
hardware_features: []
model_features:
  - chat template rendering (Qwen3.5 enable_thinking=false)
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: other
related:
  - fast-readiness-signaling
  - segment-aware-chat-template-tokenization
  - draft-model-compatibility-audit
  - least-loaded-pool-routing-adapter-affinity
  - exact-driver-bake-parity-gate
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: unmeasured as a speedup; it lets the endpoint skip an inference readiness probe. 51 of 51
      calls passed input-token accounting in the three-model local receipt (RTX 5090)
lineage:
  origin: original to switchyard (Codex); the /tokenize request and {count, tokens} response follow
    the shape of vLLM's OpenAI-server /tokenize endpoint, which switchyard's vLLM path already used
  credit:
    - Codex (switchyard live client and native engine)
    - vLLM project (/tokenize endpoint shape)
  confidence: medium
  source_urls: []
---

## What it does

switchyard's scheduler plans every request in tokens: it admits a call to a node only if the node's reserved
tokens plus the call's input tokens plus its output allowance fit the node's KV budget. The input count comes from a
tokenizer running in the scheduler, on the CPU, before anything is sent. If the engine's tokenizer or chat template
differs (a different revision, a template flag rendered differently, a missing generation prompt), every plan is off
and so is every usage report.

The probe checks this once per node, cheaply. On the first request routed to a node, the client posts the same
messages to the engine's `/tokenize` endpoint and compares the returned count with its own. A mismatch fails the
endpoint before any generation runs. Because `/tokenize` is CPU-only on the engine, the check neither runs the model
nor warms the GPU, so it replaces the "send a tiny decode and see if it answers" readiness probe that a fresh node
would otherwise need.

## How it works

Engine side (`crates/switchyard-engine/src/server.rs`): `POST /tokenize` takes `{model, messages,
add_generation_prompt, chat_template_kwargs}`, rejects `add_generation_prompt=false` and thinking mode, renders the
prompt through the same `prepare_chat` path that generation uses, and returns `{"count": n, "tokens": [...]}`. Using
the identical renderer is the point: the endpoint tells you what the model will actually see.

Client side (`crates/switchyard-live/src/serving.rs`): `verify_tokenization(model, messages, expected)` posts the
request with `add_generation_prompt: true` and `chat_template_kwargs.enable_thinking: false`, and returns an error
`local input count X disagrees with engine count Y` when they differ. In the router
(`src/runtime/routing.rs`), each node carries a `checked_tokenizer` flag; the first dispatch to that node awaits the
check with that request's own messages and expected input tokens, sets the flag, and only then streams the
completion.

Offline, the same discipline appears in the workload gauntlet: every planned request is tokenized against the three
pinned local tokenizers and the counts are kept in a receipt (`docs/receipts/native-gauntlet-plan.json`), so the
planner's numbers are checked before a pod exists.

## Why it fits the hardware and the model

It has no hardware dependence. It matters for a token-budgeted scheduler and for chat models whose templates take
flags (Qwen3.5's `enable_thinking`), where the same messages can render to different token counts. Comparing counts
rather than ids is enough to catch a wrong template or tokenizer revision in practice and keeps the response small;
the engine returns the ids too if a stricter check is wanted.

## Results

No latency was measured for the probe itself. The three-model local receipt
(`docs/receipts/native-fleet-local-rtx5090.json`) ran 17 calls per model through `switchyard-live::serving::Endpoint`
on an RTX 5090; all 51 passed input-token accounting, bounded output, streamed content and usage/DONE framing. The
native engine's startup measurements note that "the first useful inference occurs immediately after listener
telemetry; there is no inference readiness probe", which this check makes safe.

## Tradeoffs and pitfalls

- A count match does not prove id equality; two tokenizations of equal length but different ids would pass. The
  check is a cheap guard, not a full parity test, and the engine's own accuracy gates cover numerics.
- It runs once per node, on the first real request, so that request pays one extra HTTP round trip.
- The engine rejects unknown request fields and thinking mode, so the client must send exactly the flags generation
  will use; otherwise the probe fails for the wrong reason.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Fast readiness signaling: ready file, HTTP availability, front door from container start](<./fast-readiness-signaling.md>)
- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<./segment-aware-chat-template-tokenization.md>)
- [Draft-model availability search and tokenizer compatibility audit](<../methodology/draft-model-compatibility-audit.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Exact-driver bake hosts with cross-GPU generation parity gate](<./exact-driver-bake-parity-gate.md>)

<!-- END GENERATED REFERENCES -->
