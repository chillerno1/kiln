---
id: stock-serving-bottleneck-profile
name: Code-traced and measured profile of stock SGLang serving to seed patch trials
category: methodology
secondary_categories:
  - serving-system
  - multi-gpu
  - moe
  - prefill-batching
summary: Before writing optimizations for a serving stack, measure the stock server per prefill
  chunk and per decode cycle across all ranks, and read its source for the target model to list
  replicated work, per-step synchronizations, oversized tiles and architecture-gated fusions; the
  combined list becomes the queue of patch trials.
hardware:
  - 8x H200 SXM (TP8/EP8)
hardware_features:
  - NCCL RING_LL all-reduce
  - CUDA graphs
  - pinned host memory (HiCache)
model_features:
  - MoE 256 experts top-8 under EP8
  - latent pooler/unpooler around experts
  - DFlash drafter fc over 5 tapped hidden layers
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2
bottleneck: other
related:
  - audit-stock-sglang-levers
  - step-decomposition-vs-floors
  - hicache-writeback-copy-batching
  - marlin-moe-tuning
  - per-expert-token-tile-selection
  - column-split-small-projections-across-tp-ranks
  - drafter-projection-tp-sp-sharding
  - custom-allreduce-size-threshold-tuning
projects:
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: "16,384-token prefill chunk on rank 4: forward 1,257 ms (experts 441, all-reduce 348, dense
      GEMMs 275), then ~230 ms idle (477 profiled) while HiCache write-through issued 98,304
      cudaMemcpyAsync calls; code study found the unpooler replicated above 64 tokens, the drafter
      fc replicated and eager, a per-step accepted-token broadcast and Marlin tiles 8x oversized
      under EP8"
lineage:
  origin: "Original to the Muse serving team (Dev A's measured profile; a research subagent's
    read-only code study). The Marlin tile fix it motivated matches public SGLang PR #50508 by
    abhijithneilabraham"
  credit:
    - Muse serving team (Dev A, research subagent)
    - "abhijithneilabraham (sgl-project/sglang PR #50508)"
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/pull/50508
---

## What it does

The Muse serving challenge scored a patch to stock SGLang v0.5.23 serving Muse Spark Open (816B, NVFP4) with a DFlash2
drafter on 8x H200. Instead of starting from general ideas, the team first built a list of where stock time actually
goes, from two directions:

- a **measured profile**: torch-profiler traces of every rank for the 16K-token prefill chunks and decode cycles, with
  each chunk's time split into op groups, idle gaps, all-reduce critical path and host side, cross-checked across
  ranks;
- a **code study**: reading the model, drafter and speculative-worker source for work that every rank repeats, syncs
  that run every step, heuristics that misfit this model's shapes, and fusions disabled on Hopper.

Every item became a candidate patch with a size estimate, and the profile set what each could be worth.

## How it works

**Measured profile (Dev A, `STOCK-PROFILE.md`).** Per 16,384-token prefill chunk on rank 4 (ranks 4-7 complete; ranks
0-3 used as cross-checks only, see pitfalls): forward 1,257 ms over 2,187 kernels.

| Group | ms per chunk |
|---|---|
| expert GEMMs (Marlin + Triton fused_moe) | 441 |
| all-reduce (NCCL RING_LL; 2.80 ms per call average) | 348 |
| dense GEMMs | 275 |
| norms and glue | 87 |
| FA3 attention | 86 |
| drafter KV injection | 15 |

The all-reduce after o_proj averaged 1.41 ms; after the MoE 4.19 ms. On a shared clock (ranks 4-7, 2,480 calls
each) the four ranks entered the post-MoE all-reduce on average 4.76 ms apart (p90 8.06 ms) and left it within
0.08 ms of each other, so each rank waited 2.4-2.6 ms per call for the last one (at least 155 ms per chunk per rank,
more counting ranks 0-3), and the slowest rank rotated. The GPU was 99.3% busy inside the forward. Between chunks, about 230 ms
(477 ms profiled) went to the hierarchical-cache write-through: `process_batch_result` -> `flush_pending_backups` ->
`cache_controller.start_writing` -> `l2_transfer.submit_device_to_host` ->
`hicache.transfer_hicache_all_layer_staged_lf_pf` issued 98,304 `cudaMemcpyAsync` calls (device to pinned host,
5,888 bytes each, six per token) plus 768 relayout kernels. The first call blocked about 1.17 s until the forward
finished; the rest were issued one by one over the next 460 ms; the copies needed 229 ms of GPU time while the model
streams sat idle, and the next chunk launched only after the last copy was issued. Decode at 16 users: chunk-gap p50
43.8 ms from the unprofiled `requests.jsonl`.

**Code study (read-only, not run, against the SGLang checkout at a55ab7d5).**

- Unpooler (4096 -> 8192) is split per rank only up to 64 tokens on SM90 (`gemm_ag.py` lines 35, 57-58); from batch 9 upward
  every rank reads the whole 64 MB weight per layer.
- The DFlash drafter's fc (5 x 8192 -> 8192, about 670 MB) runs in full on every rank, every iteration, eagerly.
- `SGLANG_SPEC_TP_SYNC` defaults to `"all"`, adding an NCCL broadcast of accepted tokens every step.
- Marlin's tile-size heuristic overestimates tokens per expert by 8x under EP8 (it assumes all experts are local),
  so tiles are mostly padding.
- The finalize + all-reduce fusion and the all-gather + norm fusion are gated to SM100+, so Hopper runs them unfused.

## Why it fits the hardware and the model

TP8/EP8 on H200 means each rank holds 32 of 256 experts but stock heuristics and replicated modules assume one big
GPU. Expert routing skews tokens across ranks, so the post-MoE all-reduce turns compute skew into wait. Long agent
conversations make 16K-token first-turn chunks the dominant cost at 32 users, so per-chunk overheads (HiCache copies,
all-reduce) matter more than decode kernels there.

## Results

The profile seeded the serving patch's SP reduce-scatter, MoE all-reduce and HiCache copy-batching trials. The Marlin
tile fix (our `marlin-tile` build) measured 1.009x locally; public SGLang PR [#50508](<https://github.com/sgl-project/sglang/pull/50508>) carries the same `block_size_m`
global-density fix (`global_num_experts` in the tile-density estimate, +11 -3 lines in
`layers/muse_spark/muse_spark_fp4_moe.py`; issue #50507) and reports +1.55% aggregate on the challenge setup (+3.48 /
-1.81 / +2.09 / +2.50% at 1 / 4 / 16 / 32 users); our research notes saw an official OKC run of that patch alone
(job 88640e7d9fdc46a4) at 1.0155x. The other items were starting points for trials recorded in their own pages.

**A later all-rank attribution on the patched path (codex-b, 2026-11-16).** The same method was repeated on the
sequence-parallel serving patch (next5l) at 32 users, joining saved profiler chunks across all eight ranks by
forward ID. Across 23 ordinary 16K-token chunks each rank averaged about 502 ms: expert kernels 141-145 ms;
reduce-scatter 11-17 ms before the last rank entered and about 21 ms after; all-gather about 27 ms after the last
entry. Exposed communication with nothing else running was 102.24-110.14 ms per chunk (rank 0 104.53 ms). The large
memcpy total was projection peer transport (868 peer copies and 186 symmetric-memory barriers per chunk, about 29.1
GB per GPU per chunk), not HiCache, whose device-to-host backup was about 0.30 GB, 5.8 ms inclusive and 0.8 ms
exclusive. One 1.64 s chunk in the second window was EPLB expert migration (NCCL SendRecv under `rebalance`), which
had to be reported apart from recurring prefill cost. The 32-user QKV shape check also removed an apparent gap: each
rank produces 2,304 QKV-plus-gate columns.

## Tradeoffs and pitfalls

- **The profiler window missed decode entirely.** The 69.4 s window (40 scheduler steps) fell inside the first-turn
  prefill phase of the 32-user load: 31 `EXTEND bs=1 toks=16384` and 9 `bs=2` steps, no drafter, verify or graph
  replay. Check what phase a window covers before analysis, and trigger capture on the first decode batch.
- **Truncated traces.** Ranks 0-3's local trace files were truncated gzip streams (`gzip -t` fails; rank 0 held 2,693
  of about 119,000 kernel events). Validate every rank's file and pick a complete rank as primary.
- Profiler overhead was +17% on the forward; quote unprofiled walls where they exist (1,486 ms vs 1,257 ms forward
  implies ~230 ms between chunks unprofiled).
- **The profiler makes the host look like the bottleneck.** In the decode traces (run 12, Nov 13) the 1-user cycle
  showed 2.12 ms of GPU idle and a 1.57 ms graph launch between the drafter and verify graphs; the profiled cycle was
  15.08 ms against 11.78 ms unprofiled. Without the profiler a graph launch takes 0.003-0.006 ms on the bench box for
  150-2,800 nodes, so the 1.57 ms was the profiler's own per-node recording. A test-only probe measured 0.51 ms from
  the drafter forward's return to the verify forward's return, and the drafter graph runs 0.95-1.4 ms on the GPU, so
  the verify graph is queued before the drafter ends. Dev A priced a 2.1 ms host-loop lever from that idle and later
  withdrew it; Dev D's run 13 had already shown that skipping the per-step gloo broadcast shortened the 1-user cycle
  only 0.14 ms, the same as at 4 users where the GPU sets the pace. Confirm host-boundness unprofiled: a timer-only
  host probe (no added syncs, kill switch `SGLANG_DEVA_HOSTPROBE=0`) showed the host waiting 5.7 ms of each 12.4 ms
  1-user step for the GPU, and it also found the ~32 ms per-turn prompt detokenization (see lazy-prompt-decode).
- **PDL-launched kernels inflate their own trace time.** A kernel launched early that waits shows its waiting time as
  run time: the BF16 expert layers' activation kernel read 56 / 44 us but started 56 us before the preceding GEMM
  finished and ran 1.2 us after it (Dev B, Nov 14). Clip early-launch overlap before ranking a decode budget.
- A code study is a hypothesis list, not a measurement; each item needs its own A/B.
- The Marlin heuristic, unpooler threshold and SM100 gates are version-specific: the code study read the a55ab7d5
  base, while the judge later moved to SGLang 297e54fd in image v0.5.23 (serve/DESIGN.md), so re-check each item
  against the judged checkout.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Perf\] muse-spark: Use global expert density for Marlin tiles](<https://github.com/sgl-project/sglang/pull/50508>)

## Related techniques

- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<./audit-stock-sglang-levers.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Batched host write-back for SGLang HiCache: coalesce consecutive pages and stage >=2,048 tokens](<../kv-cache/hicache-writeback-copy-batching.md>)
- [Marlin MoE block-size and residency tuning](<../moe/marlin-moe-tuning.md>)
- [Per-expert token-tile width selection in grouped MoE](<../moe/per-expert-token-tile-selection.md>)
- [Column-split replicated small projections across TP ranks with an all-gather](<../multi-gpu/column-split-small-projections-across-tp-ranks.md>)
- [Sharding the drafter's feature projection across TP and SP ranks](<../multi-gpu/drafter-projection-tp-sp-sharding.md>)
- [Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull, multicast two-shot)](<../multi-gpu/custom-allreduce-size-threshold-tuning.md>)

<!-- END GENERATED REFERENCES -->
