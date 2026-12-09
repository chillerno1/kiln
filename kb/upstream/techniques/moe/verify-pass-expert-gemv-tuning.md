---
id: verify-pass-expert-gemv-tuning
name: Multi-position expert GEMV prologue and occupancy tuning
category: moe
secondary_categories:
  - speculative
  - gemm-gemv
  - launch-fusion
summary: For a multi-position speculative verify pass on MI325X, keep one expert k-unit in flight
  per wave instead of two (fewer VGPRs, more resident waves), let the expert-grouping kernel zero
  the k-split output buffers so no separate memset launch is needed, batch the LM head over all
  positions, and (planned) compute routing and the quantized activation once per layer instead of in
  every expert block.
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E, 6.0 TB/s)
hardware_features:
  - VGPR-limited wave occupancy
  - MFMA with positions as columns
  - float atomics for k-split partial sums
  - HIP graphs
model_features:
  - MoE top-6 of 256 routed experts
  - DSpark draft stack (5-token blocks, 6-position verify)
  - MXFP4 and 3-bit experts
  - FP8 dense weights
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - unique-expert-dedup-token-grouping
  - fused-router-topk-publish
  - decode-gemv-split-k-sizing
  - verify-rows-in-weight-bound-regime
  - in-gemm-routing-no-prep-kernel
  - fused-moe-routing-dispatch-chain
  - early-expert-weight-tma-before-routing
  - cuda-graphs-per-verify-width
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: 6-position verify 19.8 -> 18.2 ms from one expert k-unit per wave, ~18 ms per pass after all
      tuning, 1x MI325X; routing/activation-once prologue change planned (projected ~135 tok/s
      decode, unmeasured)
lineage:
  origin: Original to the dsx AMD runner (dsx-amd); derived from per-block gtime timing of the expert
    GEMV and from occupancy reasoning. No external source cited.
  credit:
    - the project team
    - Claude (dsx-amd session)
  confidence: high
  source_urls: []
---

## What it does

DSX's AMD runner verifies DSpark drafts by running the main model once over 6 positions (the newest token plus 5
drafts), streaming each weight tile once and multiplying it against all positions as MFMA columns. On one MI325X a
pass took ~18 ms against 8.6 ms for a plain decode token, so speculation pays only above about 2 accepted drafts per
pass. The routed experts are the largest piece of the pass. This page covers the small changes that shortened the
expert part of the verify pass, and the planned change to the expert GEMV prologue that also affects plain decode.

## How it works

Verify flow per MoE layer: the router picks top-6 experts per position; `vgroup` turns `sel[t][6]` into one job per
distinct expert with its tokens as columns (up to 16 tokens; job arrays for gate, up and down); the expert GEMV
kernel `vgemv_x` runs those jobs, with gate/up K split 4 ways and down K split 2 ways, and adds partial sums into
stored outputs.

The changes in commit [revision omitted]:

1. One k-unit in flight per wave for experts (`VXU = 1`, was 2). Each wave software-pipelines loads of "units"
   (4 weight words, scales and 4 activation words per lane) for the next iteration while computing the current one.
   Two units in flight doubled those registers. With one, VGPR use drops, more waves fit per SIMD, and the extra
   waves hide memory latency better than the deeper per-wave pipeline did. Dense FP8 verify GEMVs got the same
   treatment at a different point: `VDU = 2` k-pairs in flight (was 4).
2. k-split outputs zeroed by the grouping kernel. Because every expert job now adds into `gg`, `uu` (gate/up rows
   `[N][INTER]`) and `y` (`[T][D]`), those buffers must be zero first. `vgroup` is launched with 64 blocks: all blocks
   zero the buffers in a grid-stride loop, then blocks other than 0 return and block 0 does the grouping. That removes
   a separate memset launch from the critical path. A general `vzero` kernel clears the outputs of any job flagged
   `zero` for other k-split jobs.
3. Batched head: the LM head GEMV runs once over all verified rows instead of once per position.

The planned prologue change (FINDINGS-AMD section 7): per launch, every expert GEMV block spends ~8 us picking its
experts from the router logits and ~9 us staging and quantizing the activation, before ~15 us of streaming. The plan
is for the router's last block to write the expert list and the FP8 activation to global memory once, so expert
blocks start streaming immediately and can each stream several tiles per wave.

## Why it fits the hardware and the model

The MI325X expert GEMV is a bandwidth-bound stream whose latency is hidden by having many waves resident; CDNA3 waves
are limited by VGPRs, so registers spent on a deeper per-wave prefetch reduce the number of waves and lose more than
they gain. With 6 positions and top-6 routing, about 25 distinct experts per layer are touched (4x the bytes of one
token), so the experts dominate and anything that raises their streaming rate shows up directly. The prologue problem
comes from each block redoing per-layer work (top-k over logits, activation quantization) that is identical for all
blocks; at ~17 us out of ~32 us per block, it halves the effective bandwidth (expert GEMVs ran at ~1.7 TB/s of a
6.0 TB/s part).

## Results

All on 1x MI325X, DeepSeek-V4.1-Flash-1017 (MXFP4 + 3-bit build), greedy, short-context chat prompts.

| State | 6-position verify pass |
|---|---|
| First working-session verify pass (broken: 0 drafts accepted, before unit-testing `vgemv` against the CPU) | 40 ms |
| First verify pass (226c77c), 6 random tokens, ~36 distinct experts per layer | 22.9 ms (routed experts 9.4 ms, dense ~4.8 ms) |
| Two expert k-units per wave | 19.8 ms |
| One expert k-unit per wave (`VXU = 1`, [revision omitted]) | 18.2 ms |
| After all [revision omitted] tuning, real drafts | ~18 ms: routed experts ~7-9 ms, dense GEMVs ~3.7 ms, ~6 ms of small per-token kernels |

Replaying the pass as a HIP graph changed nothing because the pass is GPU-bound. With a ~23-26 ms total pass (draft
1.5 ms, verify 18 ms, commit and window update), DSpark gave 1.4-1.7x on code, 1.2-1.4x on math, 1.0-1.2x on
explanation and translation, and 0.94x on a short story, where the runner falls back to plain decode.

Across the whole tuning the 6-position verify went from 40 ms to ~18 ms per pass, about two plain decode steps.

The prologue change is unmeasured. Decode spent ~65 us per layer in the expert GEMVs at ~1.7 TB/s, the largest decode cost. The projection is ~135 tok/s decode (from 110-114 tok/s at 4K-256K) if expert
streaming reaches ~4 TB/s, and verify passes ~4 ms shorter.

## Tradeoffs and pitfalls

- On VGPR-limited GPUs, more waves usually beat a deeper per-wave prefetch for streaming GEMVs; measure both, since
  the best depth differed for dense (2) and expert (1) jobs.
- k-split GEMVs that add into outputs need those outputs zeroed every pass, including on graph replay. Folding the
  zeroing into a kernel that already runs (the grouping kernel) avoids an extra launch, but every block must finish
  zeroing before any expert job adds; here that ordering comes from the next launch on the same stream.
- The 22.9 ms first measurement used 6 random tokens, which touch ~36 distinct experts per layer; real drafts touch ~25.
  Compare verify timings on real drafted tokens, or the expert cost is overstated.
- dsx's NVIDIA runner hit a related bug with its batched head: the batched GEMV overran past 8 rows (illegal memory
  access in `dsx eval` since a49040e), fixed in f5299f4 by batching the head only over a verify pass's rows (<= 8)
  and running eval passes row by row. Kernels sized for verify must not be reused for passes with more rows.
- Per-block prologues are invisible in whole-kernel bandwidth numbers; a per-block timer (gtime) is what showed that
  half of each block's time was setup.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<./fused-router-topk-publish.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<../gemm-gemv/decode-gemv-split-k-sizing.md>)
- [Spend spare weight-bound step capacity on verify rows](<../speculative/verify-rows-in-weight-bound-regime.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<./in-gemm-routing-no-prep-kernel.md>)
- [Fused MoE routing and dispatch chain for prefill](<./fused-moe-routing-dispatch-chain.md>)
- [Early expert-weight streaming before routing finishes](<./early-expert-weight-tma-before-routing.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)

<!-- END GENERATED REFERENCES -->
