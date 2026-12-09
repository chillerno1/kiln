---
id: miss-burst-adaptive-swap-budget
name: Miss-burst adaptive expert swap budget
category: moe
secondary_categories:
  - offload-memory
summary: Cap the GPU expert cache at a steady 8 swaps per step, and only when the fast moving
  average of CPU-served expert picks rises above 1.25x its slow average (cold start, topic shift)
  allow a burst of up to 24 swaps per decode step or 64 per prefill chunk; in qfnx on a 16-layer
  synthetic model this cut cold experts per layer slot over the first 50 decode steps from 1.83 to
  0.74 and step time from 4.4 to 3.5 ms, with steady state unchanged.
hardware:
  - RTX 3090 (sm_86) x2 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH)
  - i7-12700K with 128 GB DDR4
  - RTX 5090 (sm_120, local dev box)
hardware_features:
  - async H2D copies on a side stream
  - pinned host RAM expert arena
model_features:
  - MoE routing locality that drifts across prompts
  - three-tier experts (GPU1 fixed, GPU0 adaptive cache, CPU RAM arena)
models:
  - Qwen3.8-Flash-Next (177B MoE)
bottleneck: PCIe
related:
  - adaptive-gpu-expert-cache
  - overlapped-expert-cache-swap-timing
  - online-learned-expert-tiering
  - cpu-gpu-split-of-ram-resident-experts
  - predictive-expert-prefetch
  - multi-gpu-tiered-expert-placement
  - ds4-vram-lru-expert-streaming
  - router-bias-toward-resident-experts
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "16-layer synthetic with a mismatched rank file (5090): cold experts per layer slot over the
      first 50 decode steps 1.83 -> 0.74, step 4.4 -> 3.5 ms; steady state and prefill unchanged.
      Live the test machine suite: 95.23% GPU expert hit rate"
lineage:
  origin: Original to the project's engines. The steady per-token swap cap (DSX_ADAPT, default 8) and
    the adaptive GPU expert cache come from dsx, the project's DeepSeek-V4.1 engine; qfnx's
    ENGINE_STATUS lists 'cold-cache swap bursts' among the ideas taken 'from dsx's the test machine
    history'. The fast/slow EWMA trigger and the decode/prefill caps were written for qfnx by its
    agent sessions; no outside source is cited.
  credit:
    - the project team
    - dsx and qfnx agent sessions
    - jesdga95 (Basalt; delta owner-table updates)
  confidence: high
  source_urls:
    - https://raw.githubusercontent.com/jesdga95/basalt/main/README.md
---

## What it does

qfnx serves the 177B Qwen3.8-Flash-Next MoE on the project's the test machine box (two RTX 3090s, an i7-12700K, 128 GB RAM) with three
expert tiers: a fixed set of the hottest experts on GPU1, an adaptive cache of experts on GPU0, and the rest executed
by the CPU from a pinned RAM arena. After each token, the adaptive cache may swap a few hot CPU-owned experts into
GPU0 slots, evicting cold ones, with the copies running on a side stream.

How many swaps to allow per step is a balance. Each swap is about 2.5 MB of DRAM reads plus a PCIe copy, competing
with the CPU's own expert work for memory bandwidth. Too few swaps and the cache warms slowly, so the CPU handles
more misses. Too many in steady state and the cache churns. The miss-burst budget keeps a small steady budget and
raises it only while misses are clearly above their long-run level, which happens after load and after the routing
distribution shifts (new topic, new prompt).

## How it works

`AdaptiveCache` in `placement.rs`:

- `record_picks(layer, picks)` is called for every token's top-k picks. Any pick whose owner is the CPU (`Cpu` or
  `CpuFile`) is pushed into `misses` as a flat index `layer * E + expert`.
- `plan_swaps()` at the end of each token deduplicates `misses` and takes m = number of distinct CPU-owned experts
  picked since the previous plan. It updates two moving averages:
  `miss_fast = 0.8 * miss_fast + 0.2 * m` (set to m on the first token) and `miss_slow = 0.99 * miss_slow + 0.01 * m`
  (starts at 0).
- `swap_budget()`: if `max_swaps == 0` the cache is static. If `miss_gain <= 0` or `miss_fast <= 1.25 * miss_slow`,
  the budget is `max_swaps` (8). Otherwise it is
  `clamp(round(miss_gain * (miss_fast - miss_slow)), max_swaps, max(swap_cap, max_swaps))`.
- The planner then takes the `budget` hottest CPU-owned candidates (by decayed usage, decay 0.97 per token) that are
  not already loading, and matches each to the coldest idle GPU0 slot of the same size class, skipping it unless the
  candidate beats the victim's usage by the 1.25 hysteresis margin. Victims become CPU-owned immediately; loaded
  experts become GPU-owned only when the copy commits.

Two supporting changes keep the swaps cheap on the host side: swap planning runs overlapped with the step (and with
drafting), and the expert owner table is updated incrementally with only the changed entries instead of being
re-uploaded whole. qfnx's research notes (NEO_ENGINES_RESEARCH_V2.md L41) credit both to the Basalt engine's delta
table-put and overlapped swap planning.

Because `miss_slow` starts at 0, the burst is active right after load and decays away as the slow average catches up.
Defaults (engine `config.rs`): `swap_miss_gain = 1.0`, `swap_cap = 24` for decode and verify steps,
`swap_cap_prefill = 64` for prefill chunks, `adapt_swaps = 8` (`QFNX_ADAPT` overrides; 0 = static placement).

## Why it fits the hardware and the model

On the test machine the CPU experts and the swap source share the same DDR4 bandwidth, and GPU0's x16 link carries the copies.
64 copies of ~2.5 MB took ~3.7 ms on the 5090's side stream, estimated ~6.5 ms at PCIe 4.0 x16: affordable once per
prefill chunk but too much on every decode step, hence the separate caps. Routing in this model has locality that
changes with content, so the miss rate has a stable baseline with spikes, which is the shape an EWMA crossover
detects well. A model with flat, uncorrelated routing would never trigger the burst and would gain nothing.

## Results

| conditions | result |
|---|---|
| 16-layer synthetic model, rank file deliberately mismatched with routing, local 5090 | cold experts per layer slot over the first 50 decode steps 1.83 -> 0.74; step 4.4 -> 3.5 ms; steady state and prefill time unchanged |
| decode cap 24 vs 64, local | no difference measured |
| steady budget 2 swaps/step instead of 8, real 48-layer model on the test machine (second profile, 3 runs) | regression: CPU picks 13.9% -> 19%, CPU wait at T=5 1.64 -> 5.6-8.4 ms; the session transcript summarized it as about 2.5x more CPU misses; default restored to 8 |
| live 21-request suite vs Strata on the test machine (MTP-4, q8 KV, 131K context) | expert picks GPU1 67.3%, GPU0 27.3%, CPU 5.4%; 5.9 adaptive-cache swaps per token; median decode 96.19 vs Strata's 82.97 tok/s (the whole engine, not this knob alone) |

A 95.23% live GPU hit rate is reported in the Antigravity transcript for the same configuration. A later live suite (ENGINE_STATUS L75) served 95.2% of expert picks from VRAM (GPU1 66.9%, GPU0 28.3%,
CPU 4.8%).

## Tradeoffs and pitfalls

- **Raw-count budgets churn.** A budget driven directly by the miss count (no fast/slow comparison) kept swapping in
  steady state and measured worse than a fixed 8. The crossover test is what makes it quiet in steady state.
- **Too small a steady budget** looks fine on a small synthetic model (no hit-rate gain above 1-2 swaps locally) but
  regresses on the real 48-layer model. Tune on the real model.
- Each swap's DRAM reads compete with CPU expert execution; that, not PCIe, is why the decode cap is 24.
- Swaps change numerics: an expert moving between the GPU and the CPU int8 path changes results slightly, so
  speculative decoding is exact only with static placement within a request (`--adapt-swaps 0`), and `--sync-swaps`
  makes runs deterministic.
- In-flight loads stay CPU-owned until commit and must never be planned twice (a duplicate in-flight swap bug was
  fixed in qfnx).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [jesdga95/basalt](<https://raw.githubusercontent.com/jesdga95/basalt/main/README.md>)

## Related techniques

- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Overlapping expert-cache swaps with the decode step](<./overlapped-expert-cache-swap-timing.md>)
- [Online-learned expert tiering with persisted placement](<./online-learned-expert-tiering.md>)
- [CPU/GPU split of RAM-resident expert work](<./cpu-gpu-split-of-ram-resident-experts.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<./predictive-expert-prefetch.md>)
- [Asymmetric multi-GPU tiered expert placement](<./multi-gpu-tiered-expert-placement.md>)
- [ds4 design: GPU-only experts streamed from SSD into a VRAM LRU cache, next-layer read-ahead, network tensor parallel](<./ds4-vram-lru-expert-streaming.md>)
- [Router bias toward GPU-resident experts](<./router-bias-toward-resident-experts.md>)

<!-- END GENERATED REFERENCES -->
