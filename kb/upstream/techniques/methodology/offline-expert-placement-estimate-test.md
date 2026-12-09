---
id: offline-expert-placement-estimate-test
name: Offline expert placement estimate test from real routing ranks
category: methodology
secondary_categories:
  - moe
  - offload-memory
summary: A CPU-only unit test builds the expert placement for the target box from the real
  calibration routing counts and prints the memory per tier and the expected share of expert picks
  each tier will serve, so a placement or budget change is sanity-checked before any GPU time.
hardware:
  - 2x RTX 3090 (sm_86)
  - i7-12700K
  - 128 GB DDR4-3200
hardware_features: []
model_features:
  - MoE routing skew
  - 48 layers x 512 routed experts
models:
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - multi-gpu-tiered-expert-placement
  - adaptive-gpu-expert-cache
  - tiered-expert-placement-vram-ram-nvme
  - vram-budget-planning-and-fit-checks
  - online-learned-expert-tiering
  - agent-session-calibration-corpus
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: Predicted pick shares GPU1 81.9% / GPU0 13.1% / CPU 5.0%; live runs measured CPU 4.8-5.4%
      (matches), GPU1 66.9-67.3% (over-predicted), GPU0 27.3-28.3% (adaptive cache made up the gap)
lineage:
  origin: Original to qfnx; the hot-to-cold first-fit order it tests follows dsx's assign() (stated in
    the placement.rs comments)
  credit:
    - qfnx Claude agent
    - the project team
  confidence: high
  source_urls: []
---

## What it does

A hybrid MoE engine that splits experts across two GPUs, host RAM and (if it must) SSD depends on one plan: which
experts live where, given the memory left after dense weights, KV cache and workspaces. A mistake in that plan shows
up only after loading tens of GB onto a shared GPU box. qfnx (the Qwen3.8-Flash-Next engine on the test machine) runs the
planner offline instead: a Rust integration test loads the calibration router counts, builds the plan for the
the test machine budget, prints how many experts and bytes land in each tier, and computes the fraction of expected expert picks
each tier serves. It asserts that nothing spills to SSD and that VRAM serves more than 70% of picks. It needs no GPU,
runs in the normal `cargo test`, and skips itself when the calibration file is absent.

## How it works

Inputs:

- `calib/expert-rank.json`: router pick counts, 48 layers x 512 experts, from 28,932 calibration tokens.
- `ExpertBitPlan::recommended`: bytes per expert per layer (layers carry different bit widths).
- `HostPlan102::default_102()`: the box's memory plan. GPU total 24 GiB each; GPU0 reserves 9.5 GiB in all: ~4.6 GiB of
  dense weights (HC 1.2, GDN Q8 2.1, QSA 0.6, shared 0.25, router 0.12, half the lm_head 0.32 GiB), 2.6 GiB NVFP4 KV
  at 256K context, 0.06 GiB GDN state, 0.85 GiB vision and ~1.4 GiB scratch; GPU1 reserves 2.0 GiB; RAM 125 GiB minus the pinned PLE table
  (320,001,536 x 170 bytes) and 14 GiB for the OS and page cache. `budget()` turns this into three numbers: GPU1
  fixed store, GPU0 adaptive cache, RAM arena.

Planning (`PlacementPlan::build_with`):

1. `ExpertRank::global_order` normalizes counts per layer (every layer routes the same number of picks per token) and
   sorts all (layer, expert) pairs hottest first.
2. Walk that order first-fit: put the expert in GPU1's fixed store if it fits, else in GPU0's adaptive cache if it
   fits, else leave it. Items that do not fit fall through, so smaller experts later in the order may still fit.
   Layers can be excluded from GPU1 (the MTP layer is, because GPU1's store is fixed and sized for the main layers).
3. Fill the RAM arena in two passes: first backing copies of every GPU0 resident (the adaptive cache can hand any
   resident back to the CPU), then everything still unplaced. What remains is "file" (read from the mmapped model).
   The plan fails loudly if a GPU0 resident has no arena copy.

The estimate (`expected_shares`): for each layer, take the per-layer routing probability of each expert from the
same counts and add it to its tier's bucket; normalize. The result is the expected fraction of picks served by
GPU1, GPU0, CPU and file.

The test, in full, is 23 lines:

```rust
let rank = ExpertRank::from_file(p).unwrap();
let plan = PlacementPlan::build(&rank.global_order(nl, ne), &bits, &HostPlan102::default_102().budget()).unwrap();
let shares = plan.expected_shares(&rank.layer_probs(nl, ne));
eprintln!("{}\nexpected pick shares (GPU1, GPU0, CPU, file): {shares:.3?}", plan.summary());
assert_eq!(plan.file_bytes, 0);
assert!(shares[0] + shares[1] > 0.7, "VRAM share {:.3}", shares[0] + shares[1]);
```

## Why it fits the hardware and the model

On the test machine the two GPUs are unequal (GPU0 holds dense weights, KV and vision; GPU1 has ~22 GiB free for experts) and
the CPU reads its experts from DDR4 (qfnx measured ~36 GB/s total DRAM traffic while CPU expert threads read the arena), so the share of picks that falls to the CPU sets decode speed.
Routing in this model is skewed, so a hot-first order puts most picks in VRAM; how much depends on the exact counts
and the exact byte budget, which is what the test computes. The check is cheap enough to run on every budget edit
(KV size, context length, a new dense tensor on GPU0).

## Results

The real-rank run on the test machine default budget (docs/ENGINE_STATUS.md, Open items):

| Tier | Experts | Bytes | Expected share of picks | Live share (qfnx v1 run) | Live share (later run) |
|---|---:|---:|---:|---:|---:|
| GPU1 fixed store | 9,206 | 22 GiB | 81.9% | 67.3% | 66.9% |
| GPU0 adaptive cache (seeded) | 6,065 | 14.5 GiB | 13.1% | 27.3% | 28.3% |
| RAM arena only (CPU) | 9,305 | 36.9 GiB arena | 5.0% | 5.4% | 4.8% |
| SSD / file | 0 | 0 | 0 | 0 | 0 |

The live figures come from the 21-request suite on the test machine (v1: median decode 96.19 tok/s; later run 142.95 tok/s
engine decode, 95.2% of picks from VRAM). The CPU share, the number that matters most for speed, was predicted
within half a point. The split between the two GPUs was not: GPU1's fixed store served about 67% of picks live
against 81.9% predicted, and GPU0's adaptive cache served about twice its predicted share.

## Tradeoffs and pitfalls

- Calibration routing is not live routing. The fixed store is chosen from calibration counts, so its hit rate on
  live traffic (agentic and chat prompts) is lower than predicted (81.9% vs ~67%). In qfnx the adaptive GPU0 cache,
  which swaps experts on live misses (5.9 swaps per token in the v1 run), absorbed the difference, so the total VRAM
  share held. An engine with only a static placement would see the full miss. Use a calibration corpus that looks
  like the serving traffic, and treat the fixed-tier estimate as an upper bound.
- The estimate only sums routing probability mass. It ignores timing: deferral, overlap of CPU work with GPU work,
  and PCIe swap cost do not appear in it. It answers "does the plan fit and where do picks go", not "how fast".
- The test silently skips without `calib/expert-rank.json`, so CI without the file proves nothing; run it on a
  machine that has the calibration output.
- The 0.7 VRAM threshold is a sanity floor, not a target; read the printed numbers.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [Calibration corpus from real agent sessions and own code, rendered with the model's chat template](<../quant-calibration/agent-session-calibration-corpus.md>)

<!-- END GENERATED REFERENCES -->
