---
id: equalize-verify-tokens-across-dp-gpus
name: Equalize and round verify-token counts across data-parallel GPUs
category: multi-gpu
secondary_categories:
  - speculative
  - launch-fusion
summary: When a data-parallel speculative step waits for its busiest GPU anyway, give every GPU the
  busiest GPU's verify-token count rounded up to a multiple of 8, and hand the spare slots to the
  sessions with the highest recent acceptance, so the step stays in a few CUDA-graph shapes at no
  extra wall time.
hardware:
  - 8x V100-SXM2-32GB (sm_70)
  - DGX-1 hybrid cube-mesh NVLink2
hardware_features:
  - CUDA graphs keyed by tokens per GPU
model_features:
  - DSpark draft model with per-session adaptive draft length
  - MoE layer that synchronizes all GPUs every layer
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - cuda-graphs-per-verify-width
  - cuda-graph-per-decode-step-shape
  - cost-model-per-step-draft-length
  - verify-window-by-batch-size
  - dp-attention-ep-moe-allgather-alltoall
projects:
  - project: volta
    status: default
    date: 2026-10-22
    result: "64 sessions, k <= 5, theta 0.35: code 25.2 tok/s per session, prose 17.6 (best fixed k 26.0
      / 17.9, no drafts 17.5); without equal counts and rounding the variable shapes ran outside
      CUDA graphs and steps cost ~25-30% more"
lineage:
  origin: Original to the project's volta engine (Volta Main Claude session); the commit message and
    DESIGN.md give the reasoning, and no outside source is cited.
  credit:
    - project contributors (Volta Main session)
  confidence: high
  source_urls: []
---

## What it does

Volta runs DeepSeek-V4.1 on 8 V100s with data-parallel attention: each GPU owns its own sessions, and every layer
ends in a MoE exchange that involves all 8 GPUs. With speculative decoding, each session drafts some number of
tokens and the verify step processes `k + 1` rows per session. When each session picks its own `k` from its recent
acceptance, every GPU ends up with a different row count, which produces a new step shape almost every step.
Volta's CUDA graphs are keyed by tokens per GPU, so new shapes run eagerly.

The fix uses the fact that the per-layer exchange makes every GPU wait for the slowest one. Giving the lighter GPUs
extra verify rows up to the busiest GPU's count does not lengthen the step, and those extra rows can carry one more
draft for the sessions most likely to accept it. Rounding the common count up to a multiple of 8 keeps the set of
shapes small enough to stay in graphs.

## How it works

Per verify pass in `spec --adaptive` (engine/src/bin/volta.rs):

1. For each session, estimate per-draft acceptance `p = acc / tried` from exponential averages (initialized to 0.6 /
   1.0), clamp to [0, 0.99], and choose the largest `j <= k` with `p^j >= theta` (theta from `VOLTA_SPEC_THETA`,
   default 0.35), minimum 1.
2. For each GPU, total its rows: `sum over its sessions of (k_s + 1)`.
3. Take the maximum over GPUs, round up to a multiple of 8, cap at `TMAX`: that is every GPU's target.
4. On each GPU, sort its sessions by acceptance rate, highest first, and hand out the spare rows
   (`target - total`) one at a time round-robin over that order, never giving a session more than `k` drafts.

```rust
let top = (0..gpus).map(|g| kk[g].iter().map(|x| x + 1).sum::<usize>()).max().unwrap_or(0);
let target = (top.div_ceil(8) * 8).min(TMAX);
// per GPU: spare = target - tot, given to sessions in descending acceptance order while kk[g][s] < k
```

## Why it fits the hardware and the model

The trick needs two things. First, a global synchronization every layer, so the busiest GPU sets the step time; in
Volta that is the MoE exchange (all-gather in, all-to-all out). Without such a barrier, padding light GPUs would just
waste their time. Second, the padded rows have to be cheap next to the cost of running outside a graph. The
records do not measure the marginal cost of the padded rows on their own; they measure the end result (adaptive
within 3% of the best fixed k) and the cost of the alternative (ungraphed variable shapes, ~25-30% slower steps).

## Results

All on 8x V100-SXM2-32GB, `volta spec`, 64 sessions, k <= 5, 48 passes (DESIGN.md, commit [revision omitted]):

| Policy | Code tok/s per session | Prose tok/s per session |
|---|---|---|
| no drafts | | 17.5 |
| best fixed k | 26.0 | 17.9 |
| adaptive with equalized, rounded counts | 25.2 | 17.6 |

The adaptive setting comes within 3% of the best fixed k on both workloads with one setting, where the best fixed k
differs per workload. Without equal counts and rounding, the shapes vary step to step, run outside CUDA graphs, and
cost about 25-30% more per step (DESIGN.md:331-334).

## Tradeoffs and pitfalls

- The padded rows still compute; if the step stops being bound by the slowest GPU (for example one GPU per session
  with no shared exchange), the padding is pure waste.
- Spare slots only help sessions whose next draft has a real chance of acceptance; the descending-acceptance order
  matters, and a session never exceeds the global `k`.
- The multiple-of-8 rounding trades a few wasted rows for few graph shapes. Coarser rounding would mean fewer graphs
  but more padding; it was not swept.
- The draft step itself was graphed separately with observed rows padded to 64, and the draft experts use the cb2
  format; about 0.2 GB per GPU is needed for graphs.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<../speculative/cost-model-per-step-draft-length.md>)
- [Verify block width chosen by running batch size](<../speculative/verify-window-by-batch-size.md>)
- [Data-parallel attention per GPU with MoE across all GPUs (one all-gather and one all-to-all per layer)](<./dp-attention-ep-moe-allgather-alltoall.md>)

<!-- END GENERATED REFERENCES -->
