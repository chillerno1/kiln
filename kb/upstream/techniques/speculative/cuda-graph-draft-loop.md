---
id: cuda-graph-draft-loop
name: CUDA-graph the draft model / MTP draft loop
category: speculative
secondary_categories:
  - launch-fusion
summary: Capture the whole drafter (draft layers, head, top-k, candidate selector, draft KV ingest)
  as CUDA graphs whose per-step inputs come from a device-side parameter block, and coalesce the
  drafter's device-to-host copies into one pinned transfer, so drafting costs kernel time instead of
  launch and sync time.
hardware:
  - 2x RTX 3090 (sm_86), GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 via PCH
  - 8x V100-SXM2-32GB (sm_70), DGX-1 NVLink2
hardware_features:
  - CUDA graphs
  - device-resident kernel parameters
  - pinned host memory staging
  - async H2D/D2H
model_features:
  - MTP head (autoregressive 1-step draft replayed K times)
  - DFlash2 5-layer block drafter
  - DSpark 3-layer draft with Markov head
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - graph-capturable-device-side-params
  - cuda-graphs-per-verify-width
  - cuda-graph-per-decode-step-shape
  - cooperative-single-launch-draft-steps
  - greedy-accept-sync-elimination
  - dflash-block-diffusion-drafter
  - native-mtp-chained-self-speculation
  - dspark-builtin-block-draft-layers
projects:
  - project: q4x
    status: default
    date: 2026-12-07
    result: M=6 step 12.56 -> 11.98 ms; pelican_t07_off 340.7 -> 379.8 tok/s (+11.5%); >2K context 339.8
      -> 361.6 tok/s (+6.4%); 2x3090
  - project: q4x
    status: default
    date: 2026-12-05
    result: DFlash2 M=8 step 15.34 -> 14.41 ms with selector; ingest fusion part of 14.95 -> 13.10 ms
  - project: q38x
    status: default
    date: 2026-12-07
    result: prefill unchanged at 3,481-3,606 tok/s; validated no regression
  - project: volta
    status: default
    date: 2026-10-22
    result: draft pass ~12 ms eager -> 10.5 ms span at 64 sessions k=3 (nsys), 3.2 ms of a 36.8 ms
      server pass at 4 sessions
lineage:
  origin: original to these projects (no outside source cited in the q4x, q38x or volta repos or
    transcripts); CUDA graphs themselves are NVIDIA's
  credit:
    - the project team + q4x agents
    - project contributors (Volta Main session)
  confidence: medium
  source_urls: []
---

## What it does

A drafter is small, so its kernels are short, and an eager drafter is dominated by host work: one launch per
kernel per draft token, a host read of each drafted token, and a sync before the next step. In q4x, the eager
DFlash2 drafter issued about 85 host launches per draft step, and eager MTP launches plus several synchronous
device-to-host copies added about 0.6 ms per speculative step (measured after the fix). Before the fix, the
session's long-context estimate put eager MTP launches plus the two synchronous copies per draft step at about 7-8 ms
per speculative round. Capturing the drafter as CUDA graphs and collapsing
its copies into one pinned transfer removes most of that. Every engine in this library with a drafter ended up
doing it.

## How it works

**Make the drafter's inputs device-resident.** A graph replays fixed kernel arguments, so anything that changes per
step must be read from device memory. q4x's DFlash2 path writes `df2_params = {pos0, ctx_start, ctx_len,
anchor_token}` (4 x i32) to the device before replay; `df2_norm_rope`, `df2_block_attn` and `df2_selector_walk_i4`
read positions and the anchor token from it. q38x makes its MTP forward capturable only when positions come from a
device buffer (`use_pos_dev && t == 1`). See [graph-capturable-device-side-params](<../launch-fusion/graph-capturable-device-side-params.md>) for the general rule.

**Choose the graph granularity.**

- q4x MTP: one graph for a single autoregressive draft step, replayed K times (the next step's input token is
  written on the device by the previous step's argmax). The MTP KV ingest after verify has one graph per
  sub-length 1..7. Graphs are keyed by sampling mode, width and a few flags.
- q4x DFlash2: the whole 5-layer drafter, the 40,960-row draft head, top-16 and the candidate-selector walk in one
  graph per `(k_out, df_splits)`. In "Wave 3", `dflash2_ingest_context` (projecting newly accepted target taps into
  the drafter's KV ring) moved inside the M=8 verify graph, removing about 22 more eager launches per step.
- volta DSpark: one graph per draft-token count, with the observed rows padded to a fixed 64 (TMAX) so every step
  has the same shape and the set of graphs stays small; the Markov bias buffer has one row per session, and the
  same commit cut the draft attention's `ATTN_SPLITS` from 8 to 4 (160 rows per split: window + indexer top-k = 640
  rows) so the captured shape stays fixed.

**Coalesce the copies.** q4x stages all host-visible draft outputs (draft ids, probabilities, verify results) in
disjoint slices of one pinned buffer (`samp_stage`) and brings them back in a single device-to-host copy and one
sync. The single-token MTP greedy path reads just `[raw_id, p_max_bits]` in one 8-byte copy. Embedding rows for the
next draft token are gathered on the host straight into a disjoint pinned slice (`gather_embed_bf16_into`, no
allocation) and uploaded asynchronously.

**Overlap with the next stage.** On the dual-GPU q4x rig, GPU1's target graph is pre-launched on the final MTP draft
step, so GPU1 starts as soon as GPU0's handoff lands. Prefill ingest into the MTP KV was split into 512-token
sub-batches in the same commit.

## Why it fits the hardware and the model

Launch cost is fixed per kernel (a few microseconds each on a 3090 with the driver path, more with a sync), while
drafter kernel time is small, so the ratio is worst exactly for drafters. An autoregressive MTP draft of K tokens
multiplies the launch count by K; a block drafter (DFlash2) has one pass but many small kernels per layer. Graphs
pay off whenever the step shapes can be made fixed: padded observed rows (volta), a small set of widths (q4x), or
per-length graphs.

## Results

| Project | Conditions | Before | After |
|---|---|---|---|
| q4x MTP ([revision omitted]) | 2x3090, Qwen4-35B-A3B, M=6 step, dense | 12.56 ms | 11.98 ms (draft 1.78 ms for 5 steps, rollback 0.01 ms) |
| q4x MTP | `pelican_t07_off` benchmark | 340.7 tok/s | 379.8 tok/s (+11.5%) |
| q4x MTP | >2K context | 339.8 tok/s | 361.6 tok/s (+6.4%) |
| q4x DFlash2 ([revision omitted]) | M=8 step with selector | 15.34 ms | 14.41 ms |
| q4x DFlash2 Wave 3 | M=8 step, ingest folded into verify graph (with other changes) | 14.95 ms | 13.10 ms |
| q38x MTP | Qwen3.8-27B, 2x3090 | prefill 3,481-3,606 tok/s | unchanged (no regression) |
| volta DSpark ([revision omitted]) | 8x V100, 64 sessions, k=3 | ~12 ms eager draft pass | 10.5 ms span in nsys (5.3 ms in dense 4-bit matmuls at 40 tokens per GPU) |
| volta DSpark | 4 sessions, server loop | | draft call 3.2 ms of a 36.8 ms pass |

Volta's gain was smaller than its design note hoped ("12 ms -> a few") at 64 sessions because the drafter's
matmuls at 40 tokens per GPU were real work, not launch overhead.

## Tradeoffs and pitfalls

- Every per-step value must come from device memory; a host scalar captured into a graph silently replays a stale
  position or anchor token. q38x guards capture behind `use_pos_dev`.
- Padding observed rows to a fixed width (volta) wastes some compute to keep one shape per draft count.
- Graph count grows with every key dimension (sampling mode, width, splits, sub-length); q4x keeps them in hash
  maps and volta added a graph cache cap in the same commit.
- Graph capture does not remove real kernel time. Profile first: at 64 sessions volta's draft was matmul-bound.
- Keep an eager fallback switch (q4x `Q4X_NO_MTP_GRAPH`) for debugging; graphed and eager runs should be compared
  token for token.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [Single cooperative launch for all draft steps with atomic cross-SM argmax](<../launch-fusion/cooperative-single-launch-draft-steps.md>)
- [Remove per-step host sync and broadcast of greedy accept results](<./greedy-accept-sync-elimination.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<./dspark-builtin-block-draft-layers.md>)

<!-- END GENERATED REFERENCES -->
