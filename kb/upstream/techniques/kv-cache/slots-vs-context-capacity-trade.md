---
id: slots-vs-context-capacity-trade
name: Slots x context share spare GPU memory, validated by long-context retrieval
category: kv-cache
secondary_categories:
  - serving-system
  - methodology
summary: Expose session count (--slots) and context length (--ctx) as one trade over the same spare
  GPU memory, sized from the per-token KV and per-session window state, and validate each
  long-context configuration with exact-key retrieval probes at zero cache reuse under a memory
  guard.
hardware:
  - 8x V100-SXM2-32GB
  - DGX-1 hybrid cube-mesh NVLink2
hardware_features: []
model_features:
  - FP4 compressed KV ~0.9 KB/token/session
  - sliding-window + compressor state ~2.8 MB per session
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - model-native-fp4-compressed-kv-storage
  - multi-token-step-kv-window-ring-sizing
  - position-bucketed-long-context-kl
  - longest-common-token-prefix-reuse
  - never-wedge-host-resource-caps
projects:
  - project: volta
    status: default
    date: 2026-10-24
    result: DP 126,041-token prompt TTFT 226.50 s; HP 250,042 tokens 468.57 s; 4 concurrent DP x 126,045
      in 296.89-297.47 s; 4 concurrent HP x 250,046 in 1,872.11 s, >= 1,753 MiB free per GPU
lineage:
  origin: Original to the project's Volta engine (Volta Main Claude session); documented in DESIGN.md,
    README 'Long prompts' and the 2026-10-24 V100 benchmark README
  credit:
    - the project team
    - Claude (Volta Main session)
  confidence: high
  source_urls: []
---

## What it does

Volta serves DeepSeek V4.1-Flash on 8 V100s with all experts in VRAM, so what remains of each GPU's 32 GB after weights
is the only room for sessions. Instead of fixing a context length, `volta-server` exposes two knobs, `--slots`
(concurrent sessions) and `--ctx` (tokens per session), and documents them as a trade over the same spare memory. A
session costs about 0.9 KB per token of FP4 compressed KV plus ~2.8 MB of fixed window and compressor state, so 2 slots
x 128K and 1 slot x 256K per GPU cost about the same. Each configuration is then validated with a retrieval probe at full
length before it is advertised.

## How it works

**Sizing.** Per GPU: `slots x (ctx x ~0.9 KB + ~2.8 MB) <= spare memory`. In data-parallel (DP) mode each GPU holds its
own sessions, so `--slots 2 --ctx 131072` gives 16 sessions of 128K across the box and `--slots 1 --ctx 262144` gives 8 of
256K. In head-parallel (HP) mode every GPU keeps a copy of every session's KV, so `--slots` is the total.

**Validation probe.** Place a unique "deployment key" at the very start of a prompt of nearly the full context, ask for
it back at the end, and require the exact key, with zero cache reuse (so the whole prompt really prefills). Run single
requests and then several concurrent ones with distinct keys, while sampling free memory per GPU (the memory guard).
Receipts record prompt tokens, TTFT, replies and minimum free memory.

## Why it fits the hardware and the model

The trade is only expressible because V4.1's per-token KV is tiny and its attention cost per token is flat (window plus
top-512 compressed rows), so a longer context costs memory and prefill time, not decode speed per token. On a model with
dense KV the same knobs exist, but the numbers would allow far fewer sessions.

## Results

| Mode and capacity (8x V100) | Prompt tokens | Time to first token |
|---|---|---|
| DP, 131,072 | 126,041 | 226.50 s |
| HP, 262,144 | 250,042 | 468.57 s |
| 4 concurrent DP, 131,072 | 4 x 126,045 | 296.89-297.47 s |
| 4 concurrent HP, 262,144 | 4 x 250,046 | 1,872.11 s wall, >= 1,753 MiB free per GPU |

All probes returned the exact key. Throughput at long context with 8 sessions (one per GPU, code, drafts on): 64K-token
prompts prefill at 2,490 tok/s total and decode at 71 tok/s per session; 128K-token prompts (before the tensor-core
indexer) at 1,430 and 46. Quality at these settings: DP perplexity 8.9423, KL top-256 0.126695, top-1 84.32%; HP 8.9417,
0.129511, 84.08%.

## Tradeoffs and pitfalls

- **A single long prompt is slow.** It prefills on its own GPU's attention at 64 tokens per step, so one 128K prompt alone
  takes minutes (226.5 s). Batching sessions across GPUs is what gives the 2,490 tok/s aggregate.
- **Margins are thin.** The DP 128K configuration had only 491 MiB free at first; the memory guard is part of the test.
- **Retrieval is not quality.** The benchmark README states the probes establish that retrieval workload, not general
  long-context quality or unmeasured configurations. The four-session DP check ran with diagnostic synchronization and
  without continuous memory observations because its guard failed at startup, as its receipt records.
- HP prefills of the four concurrent requests were serialized in one 64-row group (four active slots, no queue), which
  likely explains most of the 1,872 s wall time for four HP 250K requests.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<./model-native-fp4-compressed-kv-storage.md>)
- [Window ring with spare rows and whole-group compressor state for multi-token steps](<./multi-token-step-kv-window-ring-sizing.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<../methodology/position-bucketed-long-context-kl.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [Never-wedge resource caps for shared and unattended GPU boxes](<../hardware-os/never-wedge-host-resource-caps.md>)

<!-- END GENERATED REFERENCES -->
